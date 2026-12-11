import torch
import logging
import argparse
import core.logger as Logger
import numpy as np
import cv2
import os
import dataloader as Data
import model.Consist_RDA.core.metrics as Metrics
import time

def normal_to_minus1_1(x):
    return x * 2.0 - 1.0

def output_img(outputpic):
    outputpic[outputpic > 1.] = 1.
    outputpic[outputpic < 0.] = 0.
    outputpic = cv2.UMat(outputpic).get()
    outputpic = cv2.normalize(outputpic, None, 0, 255.0, cv2.NORM_MINMAX, cv2.CV_32F)
    outputpic = outputpic[:, :, ::-1]
    outputpic = cv2.cvtColor(outputpic, cv2.COLOR_BGR2RGB)
    return outputpic

def stage1_tdn_decomposition(args, opt, val_loader, logger):
    """Stage 1: TDN分解,保存R和L到中间目录"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建中间结果目录
    intermediate_path = os.path.join(opt['path']['results'], 'intermediate')
    os.makedirs(intermediate_path, exist_ok=True)
    
    # 加载TDN模型
    from model.TDN.TDN_network import DecomNet as create_model
    model_TDN = create_model().to(device)
    model_TDN_weight_path = "model/TDN/weights/checkpoint_LOL_TDN.pth"
    model_TDN.load_state_dict(torch.load(model_TDN_weight_path, map_location=device)['model'])
    model_TDN.eval()
    logger.info('Stage 1: TDN Model Loaded')
    
    idx = 0
    with torch.no_grad():
        for _, val_data_collect in enumerate(val_loader):
            idx += 1
            name = str(val_data_collect[1][0])
            val_data = val_data_collect[0]
            
            # TDN分解
            R, L = model_TDN(val_data['low'].to(device))
            
            # 保存R和L为numpy文件
            R_np = R.squeeze(0).detach().cpu().numpy()
            L_np = L.squeeze(0).detach().cpu().numpy()
            
            np.save(os.path.join(intermediate_path, f'{name}_R.npy'), R_np)
            np.save(os.path.join(intermediate_path, f'{name}_L.npy'), L_np)
            
            # 可选:保存GT
            if 'high' in val_data:
                high_np = val_data['high'].squeeze(0).detach().cpu().numpy()
                np.save(os.path.join(intermediate_path, f'{name}_high.npy'), high_np)
            
            if idx % 10 == 0:
                logger.info(f'Stage 1: Processed {idx} images')
    
    # 清理显存
    del model_TDN
    torch.cuda.empty_cache()
    logger.info(f'Stage 1 Finished: {idx} images decomposed')
    return idx

def stage2_rda_enhancement(args, opt_RDA, intermediate_path, logger):
    """Stage 2: RDA增强R分量"""
    import model.Consist_RDA.model as Model_RDA
    import torchvision
    
    consistency_RDA = Model_RDA.create_model(opt_RDA)
    logger.info('Stage 2: RDA Consistency Model Loaded')
    
    use_multi_step = args.multi_step is not None
    multi_step_count = args.multi_step if use_multi_step else opt_RDA.get('test', {}).get('multi_step_count', 2)
    
    consistency_RDA.netG.eval()
    totensor = torchvision.transforms.ToTensor()
    
    # 获取所有R文件
    r_files = [f for f in os.listdir(intermediate_path) if f.endswith('_R.npy')]
    
    with torch.no_grad():
        for idx, r_file in enumerate(r_files, 1):
            name = r_file.replace('_R.npy', '')
            
            # 加载R
            R_np = np.load(os.path.join(intermediate_path, r_file))
            R_np = np.transpose(R_np, (1, 2, 0))
            R_img = output_img(R_np)
            R = totensor(R_img.copy()) / 255.
            R = normal_to_minus1_1(R).unsqueeze(0)
            
            # RDA增强
            val_RDA_data = {'low': R, 'high': R}
            consistency_RDA.feed_data(val_RDA_data)
            
            if use_multi_step:
                consistency_RDA.test_multistep(steps=multi_step_count)
            else:
                consistency_RDA.test()
            
            # 保存增强后的R
            visuals_RDA = consistency_RDA.get_current_visuals()
            G_R = Metrics.tensor2img(visuals_RDA['DDPM'])
            np.save(os.path.join(intermediate_path, f'{name}_G_R.npy'), G_R)
            
            if idx % 10 == 0:
                logger.info(f'Stage 2: Processed {idx}/{len(r_files)} images')
    
    # 清理显存
    del consistency_RDA
    torch.cuda.empty_cache()
    logger.info(f'Stage 2 Finished: {len(r_files)} R components enhanced')

def stage3_ida_and_fusion(args, opt_IDA, opt, intermediate_path, result_path, logger):
    """Stage 3: IDA增强L分量并融合"""
    import model.Consist_IDA.model as Model_IDA
    import torchvision
    
    consistency_IDA = Model_IDA.create_model(opt_IDA)
    logger.info('Stage 3: IDA Consistency Model Loaded')
    
    use_multi_step = args.multi_step is not None
    multi_step_count = args.multi_step if use_multi_step else opt_IDA.get('test', {}).get('multi_step_count', 2)
    
    consistency_IDA.netG.eval()
    totensor = torchvision.transforms.ToTensor()
    
    # 获取所有L文件
    l_files = [f for f in os.listdir(intermediate_path) if f.endswith('_L.npy')]
    
    avg_psnr = 0.0
    avg_time = 0.0
    psnr_count = 0
    
    with torch.no_grad():
        for idx, l_file in enumerate(l_files, 1):
            name = l_file.replace('_L.npy', '')
            
            start_time = time.time()
            
            # 加载L
            L_np = np.load(os.path.join(intermediate_path, l_file))
            L = torch.from_numpy(L_np).float()
            L = torch.cat([L, L, L], dim=0)
            L = L.numpy()
            L = np.transpose(L, (1, 2, 0))
            L_img = output_img(L)
            L = totensor(L_img.copy()) / 255.
            L = normal_to_minus1_1(L).mean(dim=0).unsqueeze(0).unsqueeze(0)
            
            # IDA增强
            val_IDA_data = {'low': L, 'high': L}
            consistency_IDA.feed_data(val_IDA_data)
            
            if use_multi_step:
                consistency_IDA.test_multistep(steps=multi_step_count)
            else:
                consistency_IDA.test()
            
            # 获取增强后的L
            visuals_IDA = consistency_IDA.get_current_visuals()
            G_L = Metrics.tensor2img(visuals_IDA['DDPM'])
            
            # 处理灰度
            if len(G_L.shape) == 2:
                G_L = G_L[:, :, np.newaxis]
            elif G_L.shape[2] == 3:
                G_L = np.mean(G_L, axis=2, keepdims=True)
            
            # 加载增强后的R
            G_R = np.load(os.path.join(intermediate_path, f'{name}_G_R.npy'))
            
            # 融合
            I = ((G_R / 255.0) * (G_L / 255.0) * 255.0).astype(np.uint8)
            
            # GT means调整
            if args.use_gtmeans:
                high_file = os.path.join(intermediate_path, f'{name}_high.npy')
                if os.path.exists(high_file):
                    high_np = np.load(high_file)
                    normal_I = np.transpose(high_np, (1, 2, 0)) * 255.0
                    normal_I_means = np.mean(normal_I)
                    pred_I_means = np.mean(I)
                    I = (I * normal_I_means / pred_I_means).astype(np.uint8)
            
            end_time = time.time()
            inference_time = end_time - start_time
            avg_time += inference_time
            
            # 计算指标
            high_file = os.path.join(intermediate_path, f'{name}_high.npy')
            if os.path.exists(high_file):
                high_np = np.load(high_file)
                high_img = (np.transpose(high_np, (1, 2, 0)) * 255.0).astype(np.uint8)
                psnr = Metrics.calculate_psnr(I, high_img)
                avg_psnr += psnr
                psnr_count += 1
                
                if idx % 10 == 0:
                    logger.info(f'Stage 3: Processed {idx}/{len(l_files)}, PSNR: {psnr:.4f}')
            else:
                if idx % 10 == 0:
                    logger.info(f'Stage 3: Processed {idx}/{len(l_files)}')
            
            # 保存结果
            Metrics.save_img(I, os.path.join(result_path, f'{name}.png'))
            
            if args.save_images:
                Metrics.save_img(G_R, os.path.join(result_path, f'{name}_R.png'))
                Metrics.save_img(G_L.squeeze() if G_L.shape[2] == 1 else G_L,
                               os.path.join(result_path, f'{name}_L.png'))
    
    # 统计
    avg_time = avg_time / len(l_files)
    logger.info('=' * 50)
    logger.info('Stage 3 Finished!')
    logger.info(f'Total images: {len(l_files)}')
    if psnr_count > 0:
        avg_psnr = avg_psnr / psnr_count
        logger.info(f'Average PSNR: {avg_psnr:.4f}')
    logger.info(f'Average inference time: {avg_time:.4f}s')
    logger.info(f'Results saved in {result_path}')
    logger.info('=' * 50)
    
    # 保存指标
    with open(os.path.join(result_path, 'metrics.txt'), 'w') as f:
        if psnr_count > 0:
            f.write(f'Average PSNR: {avg_psnr:.4f}\n')
        f.write(f'Average inference time: {avg_time:.4f}s\n')
        f.write(f'Total images: {len(l_files)}\n')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/consist_retinex_test.json')
    parser.add_argument('--config_RDA', type=str, default='model/Consist_RDA/config/Consistency_RDA_test.json')
    parser.add_argument('--config_IDA', type=str, default='model/Consist_IDA/config/Consistency_IDA_test.json')
    parser.add_argument('-p', '--phase', type=str, choices=['val', 'test'], default='val')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('--use_gtmeans', type=bool, default=False)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('--multi_step', type=int, default=None)
    parser.add_argument('--save_images', action='store_true', default=True)
    parser.add_argument('--stage', type=int, default=0, 
                        help='Run specific stage: 1=TDN, 2=RDA, 3=IDA+Fusion, 0=All stages')

    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    args = parser.parse_args()
    opt, opt_RDA, opt_IDA = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)
    opt_RDA = Logger.dict_to_nonedict(opt_RDA)
    opt_IDA = Logger.dict_to_nonedict(opt_IDA)

    torch.manual_seed(1)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False

    Logger.setup_logger(None, opt['path']['log'], 'test', level=logging.INFO, screen=True)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))

    result_path = opt['path']['results']
    os.makedirs(result_path, exist_ok=True)
    intermediate_path = os.path.join(result_path, 'intermediate')

    # 根据stage参数决定运行哪些阶段
    if args.stage == 0 or args.stage == 1:
        logger.info('='*50)
        logger.info('Starting Stage 1: TDN Decomposition')
        logger.info('='*50)
        
        # 加载数据集
        for phase, dataset_opt in opt['datasets'].items():
            if phase == 'val':
                val_set = Data.create_dataset(dataset_opt, phase)
                val_loader = Data.create_dataloader(val_set, dataset_opt, phase)
        
        stage1_tdn_decomposition(args, opt, val_loader, logger)
    
    if args.stage == 0 or args.stage == 2:
        logger.info('='*50)
        logger.info('Starting Stage 2: RDA Enhancement')
        logger.info('='*50)
        stage2_rda_enhancement(args, opt_RDA, intermediate_path, logger)
    
    if args.stage == 0 or args.stage == 3:
        logger.info('='*50)
        logger.info('Starting Stage 3: IDA Enhancement and Fusion')
        logger.info('='*50)
        stage3_ida_and_fusion(args, opt_IDA, opt, intermediate_path, result_path, logger)
    
    logger.info('All stages completed!')