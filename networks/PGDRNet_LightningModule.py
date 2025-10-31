import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import os
from collections import defaultdict
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

from .PGDRNet import PGDRUNet
import torch.nn.functional as F

class PGDRNetModule(pl.LightningModule):
    def __init__(self, omega=0.95, learning_rate=8e-5, results_dir='results', use_rank_one=True, use_hypernetwork=True, use_physical_expert=True,
                 weight_decay=1e-4, max_epochs=450, num_tasks=3):
        super(PGDRNetModule, self).__init__()
        self.save_hyperparameters()

        self.model = PGDRUNet(
            omega=self.hparams.omega,
            use_rank_one_prior=self.hparams.use_rank_one,
            use_hyper_module=self.hparams.use_hypernetwork,
            use_physical_expert=self.hparams.use_physical_expert,
            num_tasks=self.hparams.num_tasks
        )
        self.loss_fn = nn.L1Loss()
        
        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
        
        self.validation_step_outputs = defaultdict(list)

        self.val_image_counters = defaultdict(int)

        self.gate_entropy_vals = []
        self.gate_kl_vals = []

    def forward(self, x, task_id):
        return self.model(x, task_id)

    def training_step(self, batch, batch_idx):
        lq_img, gt_img, task_id = batch
        output_img, mid_outImg = self(lq_img, task_id)
        
        if not lq_img.is_contiguous():
            lq_img = lq_img.contiguous()
        if not gt_img.is_contiguous():
            gt_img = gt_img.contiguous()
        
        loss = self.loss_fn(output_img, gt_img) + 0.1 * self.loss_fn(mid_outImg, gt_img)
        
        if loss.dim() > 0:
            loss = loss.mean()
        
        self.log('train/total_loss', loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=False)

        with torch.no_grad():
            psnr_val = self.psnr(output_img.detach(), gt_img.detach())
            ssim_val = self.ssim(output_img.detach(), gt_img.detach())
            self.log('train/psnr', psnr_val, on_epoch=True, prog_bar=True, sync_dist=False)
            self.log('train/ssim', ssim_val, on_epoch=True, prog_bar=True, sync_dist=False)
        
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.trainer.is_global_zero and batch_idx % 100 == 0:
            print(f"Training batch {batch_idx} completed")
    
    def on_train_epoch_start(self):
        if hasattr(self.trainer, 'strategy') and hasattr(self.trainer.strategy, 'barrier'):
            self.trainer.strategy.barrier()
    
    def on_train_epoch_end(self):
        if hasattr(self.trainer, 'strategy') and hasattr(self.trainer.strategy, 'barrier'):
            self.trainer.strategy.barrier()


    def on_validation_epoch_start(self):
        """在每次验证开始前，重置图片保存计数器。"""
        self.val_image_counters.clear()


    def validation_step(self, batch, batch_idx):
        lq_img, gt_img, dataset_name, task_id = batch
        task_name = dataset_name[0]
        
        device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
        with torch.autocast(device_type=device_type, enabled=False):
            lq_img_fp32 = lq_img.float()
            gt_img_fp32 = gt_img.float()
            output_img, mid_outImg = self(lq_img_fp32, task_id)
            psnr_val = self.psnr(output_img.float(), gt_img_fp32)
            ssim_val = self.ssim(output_img.float(), gt_img_fp32)

        self.validation_step_outputs[f'psnr_{task_name}'].append(psnr_val)
        self.validation_step_outputs[f'ssim_{task_name}'].append(ssim_val)
        self.validation_step_outputs['psnr_overall'].append(psnr_val)

        # collect gate metrics if available (no backprop)
        with torch.no_grad():
            decoders = []
            if hasattr(self.model, 'decoder1'): decoders.append(self.model.decoder1)
            if hasattr(self.model, 'decoder2'): decoders.append(self.model.decoder2)
            if hasattr(self.model, 'decoder3'): decoders.append(self.model.decoder3)
            entropies = []
            kls = []
            for dec in decoders:
                if hasattr(dec, '_last_gate_probs') and dec._last_gate_probs is not None:
                    # compute entropy and KL to uniform for the last block's probs
                    for probs in dec._last_gate_probs:
                        # probs: B x num_box
                        p = probs.float().clamp_min(1e-8)
                        H = (-p * p.log()).sum(dim=1).mean()
                        num_box = p.shape[1]
                        u = torch.full_like(p, 1.0/num_box)
                        KL = (p * (p.log() - u.log())).sum(dim=1).mean()
                        entropies.append(H)
                        kls.append(KL)
            if entropies:
                self.gate_entropy_vals.append(torch.stack(entropies).mean())
            if kls:
                self.gate_kl_vals.append(torch.stack(kls).mean())

        if self.trainer.is_global_zero and self.val_image_counters[task_name] < 5:

            save_dir = os.path.join(self.hparams.results_dir, f"val_epoch_{self.current_epoch}", task_name)
            os.makedirs(save_dir, exist_ok=True)
            comparison_grid = torch.cat([
                lq_img.squeeze(0), 
                output_img.squeeze(0).to(lq_img.dtype),
                mid_outImg.squeeze(0).to(lq_img.dtype),
                gt_img.squeeze(0)
            ], dim=-1)

            image_index = self.val_image_counters[task_name] + 1
            filename = os.path.join(save_dir, f"comparison_batch_{image_index:02d}.png")
            vutils.save_image(comparison_grid, filename)

            self.val_image_counters[task_name] += 1


    def on_validation_epoch_end(self):
        if not self.validation_step_outputs:
            return
        
        try:
            for key, values in self.validation_step_outputs.items():
                if values:
                    avg_metric = torch.stack(values).mean()
                    if self.trainer.is_global_zero:
                        self.log(f'val/{key}', avg_metric, sync_dist=False)
                    else:
                        self.log(f'val/{key}', avg_metric, sync_dist=False)
        except Exception as e:
            print(f"Warning: Validation metrics synchronization failed: {e}")
            for key, values in self.validation_step_outputs.items():
                if values:
                    avg_metric = torch.stack(values).mean()
                    self.log(f'val/{key}_local', avg_metric, sync_dist=False)
        
        # log gate diagnostics if collected
        if self.gate_entropy_vals:
            self.log('val/gate_entropy', torch.stack(self.gate_entropy_vals).mean(), sync_dist=False)
        if self.gate_kl_vals:
            self.log('val/gate_kl_uniform', torch.stack(self.gate_kl_vals).mean(), sync_dist=False)
        self.gate_entropy_vals.clear()
        self.gate_kl_vals.clear()

        self.validation_step_outputs.clear()

    def test_step(self, batch, batch_idx):
        lq_img, gt_img, dataset_name, task_id = batch
        task_name = dataset_name[0]
        
        device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
        with torch.autocast(device_type=device_type, enabled=False):
            lq_img_fp32 = lq_img.float()
            gt_img_fp32 = gt_img.float()
            output_img, mid_outImg = self(lq_img_fp32, task_id)
            psnr_val = self.psnr(output_img.float(), gt_img_fp32)
            ssim_val = self.ssim(output_img.float(), gt_img_fp32)
        
        self.log(f'test/psnr_{task_name}', psnr_val, sync_dist=False)
        self.log(f'test/ssim_{task_name}', ssim_val, sync_dist=False)
        self.log('test/psnr_overall', psnr_val, sync_dist=False)
        self.log('test/ssim_overall', ssim_val, sync_dist=False)
        
        return {
            'psnr': psnr_val,
            'ssim': ssim_val,
            'task_name': task_name,
            'lq_img': lq_img,
            'output_img': output_img,
            'mid_outImg': mid_outImg,
            'gt_img': gt_img
        }

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.hparams.max_epochs, eta_min=1e-6)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}