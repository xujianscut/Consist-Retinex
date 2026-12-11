import torch
import data as Data
import model as Model
import argparse
import logging
import core.logger as Logger
import core.metrics as Metrics
from tensorboardX import SummaryWriter
import os
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/Consistency_IDA.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['train', 'val'],
                        help='Run either train(training) or val(generation)', default='train')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-log_eval', action='store_true')

    # parse configs
    args = parser.parse_args()
    opt = Logger.parse(args)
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

    best_psnr = 0

    # dataset
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train' and args.phase != 'val':
            train_set = Data.create_dataset(dataset_opt, phase)
            train_loader = Data.create_dataloader(
                train_set, dataset_opt, phase)
        elif phase == 'val':
            val_set = Data.create_dataset(dataset_opt, phase)
            val_loader = Data.create_dataloader(
                val_set, dataset_opt, phase)
    logger.info('Initial Dataset Finished')

    # model - 使用 Consistency Model
    consistency_model = Model.create_model(opt)
    logger.info('Initial Consistency Model Finished')

    # Train
    current_step = consistency_model.begin_step
    current_epoch = consistency_model.begin_epoch
    n_iter = opt['train']['n_iter']

    if opt['path']['resume_state']:
        logger.info('Resuming training from epoch: {}, iter: {}.'.format(
            current_epoch, current_step))

    if opt['phase'] == 'train':
        while current_step < n_iter:
            current_epoch += 1
            for _, train_data in enumerate(train_loader):
                current_step += 1
                if current_step > n_iter:
                    break
                
                consistency_model.feed_data(train_data)
                consistency_model.optimize_parameters()
                
                # log
                if current_step % opt['train']['print_freq'] == 0:
                    logs = consistency_model.get_current_log()
                    message = '<epoch:{:3d}, iter:{:8,d}> '.format(
                        current_epoch, current_step)
                    for k, v in logs.items():
                        message += '{:s}: {:.4e} '.format(k, v)
                        tb_logger.add_scalar(k, v, current_step)
                    logger.info(message)

                # validation
                if current_step % opt['train']['val_freq'] == 0:
                    avg_psnr = 0.0
                    idx = 0
                    result_path = '{}/{}'.format(opt['path']['results'], current_epoch)
                    os.makedirs(result_path, exist_ok=True)

                    for _, val_data in enumerate(val_loader):
                        idx += 1
                        val_data = val_data[0]
                        consistency_model.feed_data(val_data)
                        
                        # 🔥 单步采样（Consistency Model 核心优势！）
                        consistency_model.test()  
                        # 或多步采样提升质量：consistency_model.test_multistep(steps=2)
                        
                        visuals = consistency_model.get_current_visuals()
                        high_img = Metrics.tensor2img(visuals['high'])
                        low_img = Metrics.tensor2img(visuals['low'])
                        fake_img = Metrics.tensor2img(visuals['DDPM'])

                        # 保存结果
                        Metrics.save_img(
                            high_img, '{}/{}_{}_high.png'.format(result_path, current_step, idx))
                        Metrics.save_img(
                            low_img, '{}/{}_{}_low.png'.format(result_path, current_step, idx))
                        Metrics.save_img(
                            fake_img, '{}/{}_{}_cm.png'.format(result_path, current_step, idx))
                        
                        avg_psnr += Metrics.calculate_psnr(fake_img, high_img)

                    avg_psnr = avg_psnr / idx
                    
                    # log
                    logger.info('# Validation # PSNR: {:.4e}'.format(avg_psnr))
                    logger_val = logging.getLogger('val')
                    logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e}'.format(
                        current_epoch, current_step, avg_psnr))
                    tb_logger.add_scalar('psnr', avg_psnr, current_step)

                    if avg_psnr > best_psnr:
                        best_psnr = avg_psnr
                        logger.info('Saving best models.')
                        consistency_model.save_network(current_epoch, current_step, best_psnr_flag=True)

                if current_step % opt['train']['save_checkpoint_freq'] == 0:
                    logger.info('Saving models and training states.')
                    consistency_model.save_network(current_epoch, current_step, best_psnr_flag=False)

        logger.info('End of training.')