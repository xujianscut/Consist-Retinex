import torch
import data as Data
import model as Model
import argparse
import logging
import core.logger as Logger
import core.metrics as Metrics
from tensorboardX import SummaryWriter
import numpy as np
import scipy.io as sio
import time
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/baseline_diffusion_ida_val.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['val'], help='val(generation)', default='val')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-log_infer', action='store_true')

    # Change to generate results with seed
    torch.manual_seed(1)

    # parse configs
    args = parser.parse_args()
    opt = Logger.parse(args)
    # Convert to NoneDict, which return None for missing key.
    opt = Logger.dict_to_nonedict(opt)

    # logging
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    Logger.setup_logger('val', opt['path']['log'], 'val', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt['path']['tb_logger'])

    # dataset
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'val':
            val_set = Data.create_dataset(dataset_opt, phase)
            val_loader = Data.create_dataloader(
                val_set, dataset_opt, phase)
    logger.info('Initial Dataset Finished')

    # model
    diffusion = Model.create_model(opt)
    logger.info('Initial Model Finished')

    diffusion.set_new_noise_schedule(
        opt['model']['beta_schedule']['val'], schedule_phase='val')
    
    logger.info('Begin Model Inference.')
    current_step = 0
    current_epoch = 0
    idx = 0

    Time_mat = np.zeros(len(val_loader))

    result_path = '{}'.format(opt['path']['results'])
    os.makedirs(result_path, exist_ok=True)
    
    for _, val_data_collect in enumerate(val_loader):
        idx += 1
        name = str(val_data_collect[1][0])
        val_data = val_data_collect[0]

        diffusion.feed_data(val_data)
        start_time = time.time()
        diffusion.test_ddim(continous=True)
        end_time = time.time()
        Time_mat[idx-1] = (end_time - start_time)
        visuals = diffusion.get_current_visuals()

        # 只取最后一步的输出（去噪完成后的结果）
        # DDPM 包含所有去噪步骤，我们只要最后一步
        ddpm_tensor = visuals['DDPM']
        
        # 根据张量维度取最后一步
        if len(ddpm_tensor.shape) == 5:  # [B, T, C, H, W]
            final_tensor = ddpm_tensor[0, -1]  # 第一个batch，最后一个时间步
        elif len(ddpm_tensor.shape) == 4:  # [B, T, H, W] 或 [T, C, H, W]
            final_tensor = ddpm_tensor[:, -1] if ddpm_tensor.shape[0] == 1 else ddpm_tensor[-1]
        else:
            final_tensor = ddpm_tensor
            
        final_img = Metrics.tensor2img(final_tensor)
        
        # 确保图像有正确的维度 (H, W, C)
        if len(final_img.shape) == 2:
            final_img = np.expand_dims(final_img, axis=2)
        
        # 只保存最终生成的结果
        Metrics.save_img(final_img, '{}/{}.png'.format(result_path, name))
        
        logger.info('Processed {}/{}: {}'.format(idx, len(val_loader), name))

    # 保存时间统计
    sio.savemat(os.path.join(result_path, 'inference_time.mat'), {'time': Time_mat})
    logger.info('Average inference time: {:.4f}s'.format(Time_mat.mean()))
    logger.info('Total inference time: {:.4f}s'.format(Time_mat.sum()))