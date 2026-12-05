import numpy as np
import torch
from torch_geometric.utils import dropout_edge, dense_to_sparse
import torch.nn.functional as F
import torch.nn as nn
from utils.tools import cal_feature_sim, EarlyStopping, check_gradients
from model.gtunet import GTUNet
import csv
from pathlib import Path


class VAE(nn.Module):
    def __init__(self, args):
        super(VAE, self).__init__()
        self.args = args
        self.input_dim = args.vae_input_dim
        self.hidden_dim = 256
        self.latent_dim = args.node_dim
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            # output mean and variance
            nn.Linear(self.hidden_dim, self.latent_dim * 2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.input_dim),
            # used to process input data in the range [0, 1]
            nn.Sigmoid()
        )
        # the reconstruction loss function uses mean square error
        self.criterion = nn.MSELoss(reduction='sum')

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    @torch.no_grad()
    def encode_mean(self, x):
        return self.encoder(x)[:, :self.latent_dim]

    def forward(self, x):
        mu_logvar = self.encoder(x)
        mu = mu_logvar[:, :self.latent_dim]
        logvar = mu_logvar[:, self.latent_dim:]
        z = self.reparameterize(mu, logvar)
        recon_x = self.decoder(z)
        # calculate the reconstruction loss
        reconstruction_loss = self.criterion(recon_x, x)
        # calculating KL divergence
        kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        total_loss = reconstruction_loss + kl_divergence
        self.last_losses = dict(reconstruction=float(reconstruction_loss.detach()),
                                kl=float(kl_divergence.detach()), total=float(total_loss.detach()))
        return z, total_loss


class CustomConv2d(nn.Module):
    """Constrained 1x1 R/P/M linear combination, independently fitted per attribute."""

    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        if (in_channels, out_channels) != (3, 1):
            raise ValueError('AMRS requires three RPM channels and one output')
        initial = nn.Conv2d(3, 1, 1, bias=False).weight.detach().abs().flatten()
        reward = torch.maximum(initial[0], initial[2]).clamp_min(1e-6)
        motivation = initial[2].clamp_min(1e-6)
        gap = initial[1].clamp_min(1e-6)
        def inverse_softplus(x):
            return x + torch.log(-torch.expm1(-x))
        self.raw_reward = nn.Parameter(inverse_softplus(reward))
        self.raw_motivation = nn.Parameter(inverse_softplus(motivation))
        self.raw_penalty = nn.Parameter(inverse_softplus(gap))

    def coefficients(self):
        reward = F.softplus(self.raw_reward)
        motivation = F.softplus(self.raw_motivation)
        penalty = -(reward + motivation + F.softplus(self.raw_penalty) + 1e-6)
        return reward, penalty, motivation

    @property
    def weight(self):
        return torch.stack(self.coefficients()).view(1, 3, 1, 1)

    def forward(self, x):
        return (torch.stack(self.coefficients())[:, None, None] * x).sum(dim=-3)


class RP_Attention(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_score = len(args.scores)
        initial_alpha = torch.rand(self.num_score).clamp_min(1e-8)
        self.alpha_logits = nn.Parameter(initial_alpha.log())
        self.convs = nn.ModuleList([CustomConv2d(3, 1) for _ in args.scores])

    @property
    def weights(self):
        return self.alpha_logits.softmax(dim=0)

    def forward(self, affinity_graphs):
        if affinity_graphs.ndim != 4 or affinity_graphs.shape[:2] != (self.num_score, 3):
            raise ValueError('Expected RPM shape [attributes, 3, N, N]')
        alpha = self.weights
        combined = torch.stack([conv(affinity_graphs[i]) for i, conv in enumerate(self.convs)])
        rp_graph = torch.sigmoid((alpha[:, None, None] * combined).sum(dim=0))
        values = torch.stack([self.cal_value(affinity_graphs[i], *conv.coefficients()[:2])
                              for i, conv in enumerate(self.convs)])
        return rp_graph, (alpha * values).sum()

    def cal_value(self, graphs, reward, penalty):
        # With mutually exclusive R/P, direct penalty gradient through ReLU may be zero.
        return F.relu(reward * graphs[0] + penalty * graphs[1]).mean()


class Multimodal_Attention(nn.Module):
    def __init__(self, args):
        super(Multimodal_Attention, self).__init__()
        self.channel = args.out
        self.shared_lin = nn.Linear(self.channel, self.channel)
        self.img_lin = nn.Linear(self.channel, self.channel)
        self.ph_lin = nn.Linear(self.channel, self.channel)

    def cal_attention_score(self, attention, shared_attention):
        attention_score = attention.square().sum() / shared_attention.square().sum().clamp_min(1e-8)
        return attention_score

    def forward(self, img_embed, ph_embed):
        shared_embed = 0.5 * (img_embed + ph_embed)

        img_attention = F.tanh(self.img_lin(img_embed))
        ph_attention = F.tanh(self.ph_lin(ph_embed))
        shared_attention = F.tanh(self.shared_lin(shared_embed))

        # modality weight calculation
        img_shared_score = self.cal_attention_score(img_attention, shared_attention)
        ph_shared_score = self.cal_attention_score(ph_attention, shared_attention)
        attention_scores = F.softmax(torch.stack([img_shared_score, ph_shared_score]), dim=0)
        img_weight = attention_scores[0]
        ph_weight = attention_scores[1]

        # modality joint Representation
        joint_embed = shared_attention * shared_embed + img_attention * img_embed + ph_attention * ph_embed

        return joint_embed, img_weight, ph_weight


class MM_GTUNets(nn.Module):
    def __init__(self, args, fold):
        super(MM_GTUNets, self).__init__()
        self.args = args
        self.fold = fold
        self.device = args.device
        self.dropout = args.dropout
        self.edge_drop = args.edge_drop
        self._vae_frozen = False
        self._use_raw_phenotype = False
        self.setup_vae_pretrain()
        self.setup_attenton()

        self.img_unet = GTUNet(in_channels=args.node_dim, hidden_channels=args.hidden, out_channels=args.out,
                               depth=args.img_depth, edge_dim=1, pool_ratios=args.pool_ratios, dropout=args.dropout)
        self.ph_unet = GTUNet(in_channels=args.node_dim, hidden_channels=args.hidden, out_channels=args.out,
                              depth=args.ph_depth, edge_dim=1, pool_ratios=args.pool_ratios, dropout=args.dropout)

        self.clf = nn.Sequential(
            torch.nn.Linear(args.out, 256),
            torch.nn.ReLU(),
            nn.BatchNorm1d(256),
            torch.nn.Linear(256, args.num_classes))
        self.classifier_dropout = nn.Dropout(getattr(args, 'classifier_dropout', 0.0))
        self.fc_skip = None
        if getattr(args, 'fc_skip', False):
            # Preserve subject-specific FC information before population aggregation.
            # Linear initializes randomly before we zero it. Preserve the CPU RNG
            # so enabling this branch does not change the fold's VAE pretraining.
            with torch.random.fork_rng(devices=[]):
                self.fc_skip = nn.Sequential(
                    nn.LayerNorm(args.node_dim, elementwise_affine=False),
                    nn.Dropout(getattr(args, 'classifier_dropout', 0.0)),
                    nn.Linear(args.node_dim, args.num_classes))
                # Begin with the original classifier's logits and learn the correction.
                nn.init.zeros_(self.fc_skip[-1].weight)
                nn.init.zeros_(self.fc_skip[-1].bias)

    def setup_vae_pretrain(self):
        self.vae = VAE(self.args)
        self.init_vae_save_path()
        self.init_vae_early_stop()

    def freeze_vae(self):
        self.vae.requires_grad_(False)
        for parameter in self.vae.parameters():
            parameter.grad = None
        self.vae.eval()
        self._vae_frozen = True

    def enable_concat_phenotype(self):
        """Use a fresh classifier on multimodal and raw phenotype features."""
        self._use_raw_phenotype = True
        self.clf = nn.Sequential(
            torch.nn.Linear(self.args.out + self.args.vae_input_dim, 256),
            torch.nn.ReLU(),
            nn.BatchNorm1d(256),
            torch.nn.Linear(256, self.args.num_classes)).to(self.device)
        self.clf.train(self.training)
        self.classifier_dropout.train(self.training)

    def enable_end_to_end_training(self):
        if not self._vae_frozen:
            raise RuntimeError('Pretrain and freeze the VAE before end-to-end training')
        self.enable_concat_phenotype()
        for parameter in self.parameters():
            parameter.requires_grad_(True)
        self.vae.requires_grad_(False)
        self.vae.eval()

    def train(self, mode=True):
        super().train(mode)
        if self._vae_frozen:
            self.vae.eval()
        return self

    def setup_attenton(self):
        self.rp_attention = RP_Attention(self.args)
        self.mm_attention = Multimodal_Attention(self.args)

    def init_vae_save_path(self):
        self.vae_save_path = str(Path(self.args.ckpt_path) / f"fold{self.fold}_pretrain.pth")

    def init_vae_optimizer(self):
        self.vae_optimizer = torch.optim.Adam(self.vae.parameters(), lr=self.args.vae_lr,
                                              weight_decay=5e-4)

    def init_vae_early_stop(self):
        self.early_stopping = EarlyStopping(patience=getattr(self.args, 'vae_early_stop', self.args.early_stop),
                                            verbose=True)

    def load_vae(self):
        if not self._vae_frozen:
            checkpoint = torch.load(self.vae_save_path, map_location=self.device, weights_only=True)
            self.vae.load_state_dict(checkpoint['state_dict'], strict=True)
            self.freeze_vae()

    def train_vae(self, ph_features, train_ind):
        if self._vae_frozen:
            raise RuntimeError('Each fold must start with a fresh VAE')
        epochs = self.args.vae_epochs
        if epochs < 1:
            raise ValueError('VAE pretraining requires at least one epoch')
        # Construct the optimizer after the complete model has moved to its device.
        self.init_vae_optimizer()
        ph_features = ph_features[train_ind].to(self.device)
        if not torch.isfinite(ph_features).all() or ((ph_features < 0) | (ph_features > 1)).any():
            raise ValueError('VAE training inputs must be finite and in [0, 1]')
        best_loss, best_epoch = float('inf'), -1
        epochs_run = 0
        self.init_vae_early_stop()
        path = Path(self.vae_save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite VAE checkpoint: {path}')
        print("Start pretraining vae...")
        with path.with_name(f'fold{self.fold}_vae_log.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['epoch', 'reconstruction', 'kl', 'total'])
            writer.writeheader()
            for epoch in range(epochs):
                epochs_run = epoch + 1
                self.vae.train()
                self.vae_optimizer.zero_grad(set_to_none=True)
                _, loss = self.vae(ph_features)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite VAE loss at epoch {epoch}')
                current = float(loss.detach())
                writer.writerow(dict(epoch=epoch, **self.vae.last_losses))
                handle.flush()
                if epoch % 100 == 0:
                    lr = self.vae_optimizer.param_groups[0]['lr']
                    print(f"VAE Epoch: {epoch},\tlr: {lr:.5f},\tloss: {current:.5f},"
                          f"\treconstruction: {self.vae.last_losses['reconstruction']:.5f},"
                          f"\tKL: {self.vae.last_losses['kl']:.5f}")
                # Loss and saved parameters describe the same pre-update state.
                if current < best_loss:
                    best_loss, best_epoch = current, epoch
                    torch.save(dict(state_dict=self.vae.state_dict(), loss=current, epoch=epoch,
                                    train_indices=np.asarray(train_ind).tolist(),
                                    input_dim=self.vae.input_dim), path)
                    print(f"VAE Epoch:{epoch} \u2714 Saved model to:{path}", flush=True)
                self.early_stopping(current, self.vae)
                if self.early_stopping.early_stop:
                    print(f"VAE Early stopping at epoch {epoch} (patience: {self.early_stopping.patience})")
                    break
                loss.backward()
                check_gradients(self.vae)
                self.vae_optimizer.step()
        self.vae_training = dict(best_epoch=best_epoch, best_loss=best_loss, epochs_run=epochs_run)
        print(f"\n => Fold {self.fold} best pretrain vae loss {best_loss:.5f}, epoch {best_epoch}\n")
        self.load_vae()
        return self.vae_training

    def create_rp_graph(self, affinity_graphs):
        rp_graph, value = self.rp_attention(affinity_graphs)

        return rp_graph, value

    def build_population_graph(self, similarity, rp_graph):
        graph = similarity * rp_graph
        topk = getattr(self.args, 'graph_topk', 0)
        if topk == 0 or graph.shape[0] <= 1:
            return graph
        # Choose neighbors without diagnostic labels; RPM only adjusts retained edges.
        # Symmetric union gives at least k and potentially more than k neighbors.
        with torch.no_grad():
            ranking = similarity.detach().clone()
            ranking.fill_diagonal_(-torch.inf)
            neighbors = ranking.topk(min(topk, len(graph) - 1), dim=1).indices
            mask = torch.zeros_like(graph, dtype=torch.bool).scatter_(1, neighbors, True)
            mask = mask | mask.T
            mask.fill_diagonal_(True)
        return graph * mask

    def cal_graph_loss(self, img_embed, ph_embed):
        L = torch.diag(self.fused_graph.sum(dim=-1)) - self.fused_graph
        img_smh_loss = self.cal_smh_loss(img_embed, L)
        ph_smh_loss = self.cal_smh_loss(ph_embed, L)
        deg_loss = self.cal_deg_loss()
        img_loss = self.args.smh * img_smh_loss + self.args.deg * deg_loss
        ph_loss = self.args.smh * ph_smh_loss + self.args.deg * deg_loss
        reward_loss = self.cal_reward_loss()
        graph_loss = self.img_weight * img_loss + self.ph_weight * (ph_loss + reward_loss)
        self.loss_terms = dict(img_smooth=img_smh_loss, ph_smooth=ph_smh_loss,
                               degree=deg_loss, reward=reward_loss, graph=graph_loss)
        return graph_loss

    def cal_smh_loss(self, embed, L):
        smoothness = torch.trace(embed.T @ L @ embed) / self.fused_graph.shape[0] ** 2
        return smoothness.clamp_min(0)

    def cal_deg_loss(self):
        degree = self.fused_graph.sum(dim=-1)
        return -torch.log(degree.clamp_min(1e-8)).mean()

    def cal_reward_loss(self):
        if not getattr(self.args, 'rpm_use_labels', True):
            # Label-free graphs have no R channel, so inverse reward is undefined.
            return self.value.new_zeros(())
        reward_loss = self.args.val * (1 / (self.value + 1e-5))
        return reward_loss

    @torch.no_grad()
    def graph_statistics(self, previous_graph):
        graph = self.fused_graph.detach()
        off_diagonal = ~torch.eye(len(graph), dtype=torch.bool, device=graph.device)
        edges = graph[off_diagonal]
        updates = (graph - previous_graph)[off_diagonal].abs()
        alpha_gradient = self.rp_attention.alpha_logits.grad
        if alpha_gradient is None:
            raise RuntimeError('Missing adaptive graph alpha gradient')
        statistics = dict(edge_min=float(edges.min()), edge_mean=float(edges.mean()), edge_max=float(edges.max()),
                          edge_std=float(edges.std(unbiased=False)), density=float((edges > 0).float().mean()),
                          update_mean=float(updates.mean()), update_max=float(updates.max()),
                          alpha_grad_norm=float(alpha_gradient.norm()))
        for name, alpha, conv in zip(self.args.scores, self.rp_attention.weights, self.rp_attention.convs):
            gradients = [parameter.grad for parameter in conv.parameters()]
            if any(gradient is None for gradient in gradients):
                raise RuntimeError(f'Missing adaptive graph beta gradient: {name}')
            statistics[name + '/alpha'] = float(alpha)
            for channel, coefficient in zip(('R', 'P', 'M'), conv.coefficients()):
                statistics[name + '/beta_' + channel] = float(coefficient)
            statistics[name + '/beta_grad_norm'] = float(torch.stack([gradient.norm() for gradient in gradients]).norm())
        return statistics

    @torch.no_grad()
    def modality_statistics(self):
        """Current attention weights; these are not whole-model attributions."""
        return dict(img_weight=float(self.img_weight.detach()), ph_weight=float(self.ph_weight.detach()))

    def forward(self, img_features, ph_features, affinity_graphs):
        img_features = img_features.to(self.device)
        ph_features = ph_features.to(self.device)
        raw_ph_features = ph_features
        affinity_graphs = affinity_graphs.to(self.device)

        # reconstruction of phenotypic features
        if not self._vae_frozen:
            raise RuntimeError('Pretrain or restore and freeze the fold VAE before forwarding')
        ph_features = self.vae.encode_mean(ph_features)

        # construct the affinity graph
        self.rp_graph, self.value = self.create_rp_graph(affinity_graphs)

        # feature fusion and calculate the similarity of fused multimodal features
        fused_embed = torch.cat((img_features, ph_features), dim=1)
        self.fused_sim = cal_feature_sim(fused_embed)

        # compute adaptive reward population graph
        self.fused_graph = self.build_population_graph(self.fused_sim, self.rp_graph)
        fused_index, fused_attr = dense_to_sparse(self.fused_graph)
        fused_attr = fused_attr.view(-1, 1)

        # edge dropout
        if self.training and (self.edge_drop > 0):
            fused_index, fused_mask = dropout_edge(fused_index, p=self.edge_drop, training=True)
            fused_attr = fused_attr[fused_mask]

        img_embed = self.img_unet(img_features, fused_index, fused_attr)
        ph_embed = self.ph_unet(ph_features, fused_index, fused_attr)

        # obtain modality-joint representation and update weights of imaging and phenotypic data
        self.joint_embed, self.img_weight, self.ph_weight = self.mm_attention(img_embed, ph_embed)

        # computing graph loss
        graph_loss = self.cal_graph_loss(img_embed, ph_embed)

        classifier_input = (torch.cat((self.joint_embed, raw_ph_features), dim=1)
                            if self._use_raw_phenotype else self.joint_embed)
        classifier_features = self.clf[0](classifier_input)
        classifier_features = self.clf[1](classifier_features)
        classifier_features = self.clf[2](classifier_features)
        outputs = self.clf[3](self.classifier_dropout(classifier_features))
        if self.fc_skip is not None:
            outputs = outputs + self.fc_skip(img_features)

        return outputs, graph_loss
