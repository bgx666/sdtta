import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from methods.base import TTAMethod
from utils.registry import ADAPTATION_REGISTRY
from methods.utils import *
from conf import cfg

@ADAPTATION_REGISTRY.register()
class SDTTA(TTAMethod):
    def __init__(self, cfg, model, num_classes):
        self.num_classes = num_classes
        self.num_blocks = cfg.SDTTA.DEFAULT_NUM_BLOCKS
        self.entropy_margin = cfg.SDTTA.ENTROPY_MARGIN * np.log(num_classes)
        
        # KL divergence tracking
        self.encoder_kl_divs = []
        self.kl_ema_alpha = cfg.SDTTA.KL_EMA_ALPHA
        self.batch_count = 0
        
        super().__init__(cfg, model, num_classes)
        
        print(f"\n{'='*60}")
        print(f"SDTTA Initialized:")
        print(f"  Model: {cfg.MODEL.ARCH}")
        print(f"  Blocks: {self.num_blocks}")
        print(f"  KL EMA α: {self.kl_ema_alpha}")
        print(f"{'='*60}\n")

    def configure_model(self):
        """Configure model with meta networks and auxiliary classifiers."""
        # 1. Parse model structure
        self._build_model_components(cfg.MODEL.ARCH)
        
        # 2. Freeze backbone, enable meta networks and aux classifiers
        self.model.requires_grad_(False)
        for meta in self.model.meta_parts:
            meta.requires_grad_(True)
        for aux in self.model.aux_classifiers:
            aux.requires_grad_(True)
        # for encoder in self.model.encoders:
        #     for name, module in encoder.named_modules():
        #         if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
        #             module.requires_grad_(True)
        # for name, module in self.model.conv1.named_modules():
        #     if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
        #         module.requires_grad_(True)
        
        # 3. Setup optimizers with parameter checks
        self.model.train()
        
        # Collect parameters for each optimizer
        aux_params = [p for aux in self.model.aux_classifiers for p in aux.parameters() if p.requires_grad]
        meta_params = [p for meta in self.model.meta_parts for p in meta.parameters() if p.requires_grad]

        # 4. Print optimizer parameter counts
        print(f"\n✓ Parameter Counts:")
        print(f"  - Main optimizer (BN layers): {sum(p.numel() for p in self.model.parameters() if p.requires_grad)} parameters")
        print(f"  - Meta optimizer: {sum(p.numel() for p in meta_params)} parameters")
        print(f"  - Aux optimizer: {sum(p.numel() for p in aux_params)} parameters")
        
        # Auxiliary classifier optimizer
        if aux_params:
            self.aux_optimizer = torch.optim.Adam(
                aux_params,
                lr=cfg.SDTTA.AUX_LR,
            )
            print(f"✓ Created aux_optimizer with {len(aux_params)} parameters")
        else:
            self.aux_optimizer = None
            print("⚠ No parameters for aux_optimizer, skipping creation")
        
        # Meta network optimizer
        if meta_params:
            self.meta_optimizer = torch.optim.Adam(
                meta_params,
                lr=1e-3,
                weight_decay=5e-3
            )
            # self.meta_optimizer = torch.optim.SGD(
            #     meta_params,
            #     lr=1e-3,
            #     weight_decay=cfg.SDTTA.WEIGHT_DECAY,
            #     momentum=0.9,
            # )
            print(f"✓ Created meta_optimizer with {len(meta_params)} parameters")
        else:
            self.meta_optimizer = None
            print("⚠ No parameters for meta_optimizer, skipping creation")
        
        print(f"\n✓ Optimizer Summary:")
        print(f"  - Main optimizer (BN layers): LR={cfg.OPTIM.LR}")
        print(f"  - Meta optimizer: {'Active' if self.meta_optimizer else 'Inactive'}")
        print(f"  - Aux optimizer: {'Active' if self.aux_optimizer else 'Inactive'}")

    def _build_model_components(self, arch_name):
        """Build encoders, meta blocks, and auxiliary classifiers."""
        struct = get_model_structure(self.model, arch_name)
        self.model.conv1 = struct['conv1']
        self.model.classifier = struct['classifier']
        self.module_list = struct['module_list']
        self.model.stage_index = struct['stage_index']
        
        # Compute stage boundaries
        stage_starts = [0]
        stage_ends = []
        for i, num_block in enumerate(self.num_blocks):
            stage_ends.append(stage_starts[i] + num_block - 1)
            if i < len(self.num_blocks) - 1:
                stage_starts.append(stage_ends[i] + 1)
        
        # Build meta blocks
        in_out_depths = []
        in_out_heights = []
        start = 0
        for num_block in self.num_blocks:
            in_out_depths.append((struct['input_depth_list'][start], 
                                 struct['input_depth_list'][start + num_block]))
            in_out_heights.append((struct['input_height_list'][start], 
                                  struct['input_height_list'][start + num_block]))
            start += num_block
        
        self.model.meta_parts = nn.ModuleList([
            build_sep_meta_block(in_out_depths[i], in_out_heights[i], 
                               blocks=self.num_blocks[i])
            for i in range(len(self.num_blocks))
        ]).to(self.device)
        
        # Build encoders with meta blocks and auxiliary classifiers
        self.model.aux_classifiers = nn.ModuleList()
        encoders = []
        meta_idx = 0
        current_meta = None
        
        for i, encoder in enumerate(self.module_list):
            # Create auxiliary classifier
            out_channels = struct['input_depth_list'][i + 1]
            self.model.aux_classifiers.append(
                AuxiliaryClassifier(out_channels, self.num_classes).to(self.device)
            )
            
            # Attach meta block at stage start
            if i in stage_starts:
                current_meta = self.model.meta_parts[meta_idx]
                meta_idx += 1
            
            # Wrap encoder
            is_stage_end = i in stage_ends
            encoders.append(one_part_of_networks(
                encoder, current_meta, is_last=is_stage_end
            ))
            
            # Detach meta block at stage end
            if is_stage_end:
                current_meta = None
        
        self.model.encoders = nn.ModuleList(encoders)

    def collect_params(self):
        """Collect BN parameters for TTA optimization (main optimizer)."""
        params = []
        names = []
        
        # BN parameters from encoders
        for i, encoder in enumerate(self.model.encoders):
            for name, module in encoder.named_modules():
                if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                    if module.weight is not None and module.weight.requires_grad:
                        params.append(module.weight)
                        names.append(f"encoders.{i}.{name}.weight")
                    if module.bias is not None and module.bias.requires_grad:
                        params.append(module.bias)
                        names.append(f"encoders.{i}.{name}.bias")
        
        # BN parameters from conv1
        for name, module in self.model.conv1.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                if module.weight is not None and module.weight.requires_grad:
                    params.append(module.weight)
                    names.append(f"conv1.{name}.weight")
                if module.bias is not None and module.bias.requires_grad:
                    params.append(module.bias)
                    names.append(f"conv1.{name}.bias")
        
        print(f"✓ Collected {len(params)} BN parameters for main optimizer")
        return params, names

    def _load_pretrained_weights(self, path):
        """Load pre-trained weights from checkpoint."""
        state_dict = torch.load(path, map_location=self.device)
        # Remove 'model.' prefix if present
        state_dict = {
            k[6:] if k.startswith('model.') else k: v 
            for k, v in state_dict.items()
        }
        self.model.load_state_dict(state_dict, strict=False)
        print(f"✓ Loaded pre-trained weights from {path}")

    def _compute_meta_weights(self):
        """Compute meta block weights based on EMA KL divergence."""
        if not self.encoder_kl_divs:
            return [0.0] * len(self.model.encoders)
        
        kl_array = np.array(self.encoder_kl_divs[:-1])
        mean_kl = np.mean(kl_array)
        above_mean = kl_array > mean_kl
        
        if not np.any(above_mean):
            return [0.0] * len(self.encoder_kl_divs)
        
        kl_above = kl_array[above_mean]
        min_kl, max_kl = np.min(kl_above), np.max(kl_above)
        
        if max_kl == min_kl:
            weights = [1.0 if above else 0.0 for above in above_mean]
        else:
            weights = [
                (kl - mean_kl) / (max_kl - mean_kl) if above else 0.0
                for kl, above in zip(kl_array, above_mean)
            ]
        
        # Pad to match encoder count
        return weights + [0.0] * (len(self.encoder_kl_divs) - len(weights))

    def _update_kl_ema(self, aux_outputs, final_output):
        """Update EMA KL divergence and return current KL loss."""
        final_probs = F.softmax(final_output.detach(), dim=1)
        kl_divs = []
        kl_loss = 0.0
        
        for aux_out in aux_outputs:
            kl_div = F.kl_div(
                F.log_softmax(aux_out, dim=1), 
                final_probs, 
                reduction='batchmean'
            )
            kl_divs.append(kl_div.item())
            kl_loss += kl_div
        
        kl_loss /= len(aux_outputs)

        # Update EMA
        if not self.encoder_kl_divs:
            self.encoder_kl_divs = kl_divs
        else:
            self.encoder_kl_divs = [
                self.kl_ema_alpha * old + (1 - self.kl_ema_alpha) * new
                for old, new in zip(self.encoder_kl_divs, kl_divs)
            ]
        
        
        return kl_loss

    def _has_gradients(self, optimizer):
        """Check if any parameter in the optimizer has gradients."""
        if optimizer is None:
            return False
        
        for group in optimizer.param_groups:
            for param in group['params']:
                if param.grad is not None and param.grad.abs().sum() > 0:
                    return True
        return False

    def loss_calculation(self, x):
        """Forward pass and loss computation."""
        imgs = x[0]
        
        # Compute meta weights
        weights = self._compute_meta_weights()
        self.batch_count += 1
        
        # Forward through conv1
        out = self.model.conv1(imgs)
        
        # Forward through encoders
        aux_outputs = []
        y = None
        for i, encoder in enumerate(self.model.encoders):
            if i in self.model.stage_index:
                y = None
            
            weight = weights[i] if i < len(weights) else 0.0
            out, y = encoder(out, y, weight)
            
            # Detach for auxiliary classifier
            aux_outputs.append(self.model.aux_classifiers[i](out.detach()))
        
        # Final classification
        final_out = self.model.classifier(out)
        
        # Compute losses
        kl_loss = self._update_kl_ema(aux_outputs, final_out)
        reg_loss = sum(
            enc.btsloss for enc in self.model.encoders 
            if enc.btsloss is not None
        ) / len(self.num_blocks)
        ent_loss, _ = entropy_minimization(final_out, e_margin=self.entropy_margin)
        
        total_loss = cfg.SDTTA.LAMBDA_REG * reg_loss + ent_loss + kl_loss
        
        return final_out, total_loss

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """Forward pass with adaptation."""
        outputs, loss = self.loss_calculation(x)
        
        loss.backward()
        
        # Update optimizers only if they have gradients
        if self._has_gradients(self.optimizer):
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        if self.meta_optimizer is not None and self._has_gradients(self.meta_optimizer):
            self.meta_optimizer.step()
            self.meta_optimizer.zero_grad()
        
        if self.aux_optimizer is not None and self._has_gradients(self.aux_optimizer):
            self.aux_optimizer.step()
            self.aux_optimizer.zero_grad()
        
        return outputs
