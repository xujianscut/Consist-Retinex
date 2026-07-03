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
import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, 
                        default='config/Consistency_RDA_test.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['val', 'test'],
                        help='Run validation or test', default='val')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-log_eval', action='store_true')
    parser.add_argument('--multi_step', type=int, default=None,
                        help='Use multi-step sampling (e.g., 2)')
    parser.add_argument('--save_images', action='store_true', default=True,
                        help='Save generated images')

    # parse configs
    args = parser.parse_args()
    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)

    # logging
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(None, opt['path']['log'],
                        'test', level=logging.INFO, screen=True)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))

    # dataset
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'val':
            test_set = Data.create_dataset(dataset_opt, phase)
            test_loader = Data.create_dataloader(
                test_set, dataset_opt, phase)
    logger.info('Initial Dataset Finished')

    # model
    consistency_model = Model.create_model(opt)
    logger.info('Initial Consistency Model Finished')
    logger.info(f'Model loaded from: {opt["path"]["resume_state"]}')

    # Test
    result_path = opt['path']['results']
    os.makedirs(result_path, exist_ok=True)
    
    # 决定采样模式
    use_multi_step = args.multi_step is not None
    multi_step_count = args.multi_step if use_multi_step else opt['test'].get('multi_step_count', 2)
    
    if use_multi_step:
        logger.info(f'Using multi-step sampling with {multi_step_count} steps')
    else:
        logger.info('Using single-step sampling (Consistency Model)')

    avg_psnr = 0.0
    avg_ssim = 0.0
    avg_time = 0.0
    idx = 0

    logger.info('Starting testing...')
    
    consistency_model.netG.eval()
    with torch.no_grad():
        for _, test_data in enumerate(test_loader):
            idx += 1
            test_data = test_data[0]
            
            # feed data
            consistency_model.feed_data(test_data)
            
            # sampling
            start_time = time.time()
            if use_multi_step:
                consistency_model.test_multistep(steps=multi_step_count)
            else:
                consistency_model.test()  # single-step
            end_time = time.time()
            
            inference_time = end_time - start_time
            avg_time += inference_time
            
            # get results
            visuals = consistency_model.get_current_visuals()
            high_img = Metrics.tensor2img(visuals['high'])
            low_img = Metrics.tensor2img(visuals['low'])
            fake_img = Metrics.tensor2img(visuals['DDPM'])
            
            # calculate metrics
            psnr = Metrics.calculate_psnr(fake_img, high_img)
            # ssim = Metrics.calculate_ssim(fake_img, high_img)  # 如果有SSIM函数
            
            avg_psnr += psnr
            # avg_ssim += ssim
            
            # save images
            if args.save_images:
                Metrics.save_img(
                    high_img, '{}/{:04d}_high.png'.format(result_path, idx))
                Metrics.save_img(
                    low_img, '{}/{:04d}_low.png'.format(result_path, idx))
                Metrics.save_img(
                    fake_img, '{}/{:04d}_enhanced.png'.format(result_path, idx))
            
            # log progress
            if idx % 10 == 0:
                logger.info(f'Processed {idx} images, Current PSNR: {psnr:.4f}, Time: {inference_time:.4f}s')

    # Calculate average metrics
    avg_psnr = avg_psnr / idx
    # avg_ssim = avg_ssim / idx
    avg_time = avg_time / idx
    
    # Final log
    logger.info('=' * 50)
    logger.info('Testing Finished!')
    logger.info(f'Total images: {idx}')
    logger.info(f'Average PSNR: {avg_psnr:.4f}')
    # logger.info(f'Average SSIM: {avg_ssim:.4f}')
    logger.info(f'Average inference time: {avg_time:.4f}s')
    logger.info(f'Sampling mode: {"Multi-step (%d)" % multi_step_count if use_multi_step else "Single-step"}')
    logger.info(f'Results saved to: {result_path}')
    logger.info('=' * 50)
    
    # Save metrics to file
    with open(os.path.join(result_path, 'metrics.txt'), 'w') as f:
        f.write(f'Average PSNR: {avg_psnr:.4f}\n')
        # f.write(f'Average SSIM: {avg_ssim:.4f}\n')
        f.write(f'Average inference time: {avg_time:.4f}s\n')
        f.write(f'Sampling mode: {"Multi-step (%d)" % multi_step_count if use_multi_step else "Single-step"}\n')
        f.write(f'Total images: {idx}\n')