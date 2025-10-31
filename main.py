import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning import seed_everything
import os
import datetime

from data_processing.IR_Dateset import get_data_loaders
from networks.PGDRNet_LightningModule import PGDRNetModule

class MetricsCallback(pl.Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.global_rank != 0: return
        metrics = trainer.callback_metrics
        print(f"\n----- Epoch {trainer.current_epoch} Validation Metrics -----")
        
        overall_psnr = metrics.get('val/psnr_overall')
        if overall_psnr is not None:
            print(f"  - Overall PSNR: {overall_psnr:.4f}")

        for key, value in metrics.items():
            if key.startswith('val/psnr_') and key != 'val/psnr_overall':
                task_name = key.replace('val/psnr_', '')
                print(f"  - {task_name} PSNR: {value:.4f}")
        print("----------------------------------------")

def run_experiment():
    root_dir_train = '/home/u10250137/jupyterlab/zmx/dataset/train'
    root_dir_test = '/home/u10250137/jupyterlab/zmx/dataset/test'
    
    val_patch_size = 0

    print("--- Loading Training Data ---")
    train_loader, num_tasks, _ = get_data_loaders(
        root_dir_train, batch_size=4, patch_size=256, 
        num_workers=8, shuffle=True, return_dataset_name=False
    )
    
    print("--- Loading Validation Data ---")
    val_loader, _, task_to_id = get_data_loaders(
        root_dir_test, batch_size=1, patch_size=val_patch_size,
        num_workers=8, shuffle=False, return_dataset_name=True
    )
    task_names = list(task_to_id.keys())
    print(f"--- Data loading complete, found {num_tasks} tasks: {task_names} ---\n")

    # --- Complete Experiment Configuration ---
    seed_everything(42, workers=True)

    exp_name = "Complete_PGDRNet"
    print(f"\n{'='*80}\n  STARTING EXPERIMENT: {exp_name}\n{'='*80}\n")
    
    results_dir = f"results/{exp_name}"
    logger = TensorBoardLogger('logs', name=exp_name)
    
    all_callbacks = [MetricsCallback(), LearningRateMonitor(logging_interval='epoch')]
    
    overall_checkpoint = ModelCheckpoint(
        monitor='val/psnr_overall', 
        dirpath=f'checkpoints/{exp_name}', 
        filename='best-model-overall-{epoch}-{val/psnr_overall:.2f}', 
        mode='max', 
        save_top_k=1,
        save_last=True
    )
    all_callbacks.append(overall_checkpoint)
    
    for task in task_names:
        task_checkpoint = ModelCheckpoint(
            monitor=f'val/psnr_{task}',
            dirpath=f'checkpoints/{exp_name}/best_{task}',
            filename=f'best-model-{task}-{{epoch}}-{{val/psnr_{task}:.2f}}',
            mode='max',
            save_top_k=1
        )
        all_callbacks.append(task_checkpoint)
    
    max_epochs = 450
    model = PGDRNetModule(
        omega=0.95,
        learning_rate=8e-5,
        results_dir=results_dir,
        use_rank_one=True,
        use_hypernetwork=True,
        use_physical_expert=True,
        weight_decay=1e-4,
        max_epochs=max_epochs,
        num_tasks=num_tasks
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs, 
        logger=logger, 
        callbacks=all_callbacks, 
        check_val_every_n_epoch=10, 
        accelerator='gpu',
        devices=-1,
        strategy=DDPStrategy(
            find_unused_parameters=True,
            timeout=datetime.timedelta(seconds=3600),  
            static_graph=False,  
            broadcast_buffers=False,  
            gradient_as_bucket_view=True,  
        ),
        accumulate_grad_batches=4,
        precision='bf16-mixed',
        sync_batchnorm=True,
        gradient_clip_val=0.5
    )

    print(f"================== Starting Training for {exp_name} ==================")
    trainer.fit(model, train_loader, val_loader)
    
    print(f"\n================== Training Finished for {exp_name} ==================")

if __name__ == '__main__':
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    run_experiment()