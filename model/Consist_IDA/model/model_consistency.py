import logging
from collections import OrderedDict
import torch
import torch.nn as nn
import os

try:
    import model.networks as networks
except ImportError:
    import model.Consist_IDA.model.networks as networks

from .base_model import BaseModel
logger = logging.getLogger('base')


class ConsistencyModel(BaseModel):
    """
    Consistency Model for Low-Light Enhancement
    修正版：标准边界条件 + 随机 sigma 的固定点约束
    """
    def __init__(self, opt):
        super(ConsistencyModel, self).__init__(opt)
        
        # 定义 student 模型（在线更新）
        self.netG = self.set_device(networks.define_G(opt))
        
        # 定义 target 模型（EMA更新）
        self.target_netG = self.set_device(networks.define_G(opt))
        self.target_netG.eval()
        for param in self.target_netG.parameters():
            param.requires_grad = False
        
        # 初始化 target = student
        self._copy_params(self.netG, self.target_netG)
        
        # Consistency Model 参数
        self.sigma_min = opt['model'].get('sigma_min', 0.002)
        self.sigma_max = opt['model'].get('sigma_max', 80.0)
        self.sigma_data = opt['model'].get('sigma_data', 0.5)
        self.rho = opt['model'].get('rho', 7.0)
        self.N = opt['model'].get('num_scales', 40)

        self.time_step_gap_min = opt['model'].get('time_step_gap_min', 1)
        self.time_step_gap_max = opt['model'].get('time_step_gap_max', 2)
        
        # EMA 参数
        self.ema_rate = opt['train'].get('ema_rate', 0.9999)
        self.current_step = 0
        
        if self.opt['phase'] == 'train':
            self.netG.train()
            self.set_loss()
            
            # 优化器
            optim_params = list(self.netG.parameters())
            self.optG = torch.optim.AdamW(
                optim_params, lr=opt['train']["optimizer"]["lr"])
            self.log_dict = OrderedDict()
            
        self.load_network()
        self.print_network()

    def _copy_params(self, src, dst):
        """复制参数"""
        for src_param, dst_param in zip(src.parameters(), dst.parameters()):
            dst_param.data.copy_(src_param.data)

    def _update_ema(self):
        """EMA更新 target 模型"""
        ema_rate = min(self.ema_rate, (1 + self.current_step) / (10 + self.current_step))
        
        for target_param, param in zip(self.target_netG.parameters(), 
                                       self.netG.parameters()):
            target_param.data.mul_(ema_rate).add_(param.data, alpha=1 - ema_rate)

    def get_karras_sigmas(self, n_steps=None):
        """生成 Karras 噪声时间表"""
        if n_steps is None:
            n_steps = self.N
        
        rho = self.rho
        sigma_min = self.sigma_min
        sigma_max = self.sigma_max
        
        ramp = torch.linspace(0, 1, n_steps)
        min_inv_rho = sigma_min ** (1 / rho)
        max_inv_rho = sigma_max ** (1 / rho)
        sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
        
        return sigmas

    def get_scalings(self, sigma):
        """
        ✅ 标准 Consistency Model scalings
        边界条件：当 sigma → 0 时，c_skip → 1, c_out → 0
        """
        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2) ** 0.5
        c_in = 1 / (sigma ** 2 + self.sigma_data ** 2) ** 0.5
        return c_skip, c_out, c_in

    def consistency_function(self, model, x_t, sigma, condition):
        """
        一致性函数 f_θ(x_t, t, condition)
        
        Args:
            model: 模型 (student 或 target)
            x_t: 加噪图像 [B, 3, H, W]
            sigma: 噪声水平 [B] or scalar
            condition: 条件图像 (low-light) [B, 3, H, W]
        
        Returns:
            denoised: 去噪后的图像 [B, 3, H, W]
        """
        # 计算缩放系数
        c_skip, c_out, c_in = self.get_scalings(sigma)
        
        # 扩展维度以匹配 batch
        c_skip = c_skip.view(-1, 1, 1, 1)
        c_out = c_out.view(-1, 1, 1, 1)
        c_in = c_in.view(-1, 1, 1, 1)
        
        # 转换时间戳（1000 * 0.25 * log(sigma)）
        t = 1000 * 0.25 * torch.log(sigma + 1e-44)
        t = t.view(-1, 1)  # [B, 1]
        
        # 输入拼接 [condition, scaled_noisy_image]
        x_in = torch.cat([condition, c_in * x_t], dim=1)  # [B, 6, H, W]
        
        # 调用模型的 denoise 方法
        if isinstance(model, nn.DataParallel):
            model_output = model.module.denoise(x_in, t)
        else:
            model_output = model.denoise(x_in, t)
        
        # 应用边界条件 (skip connection)
        denoised = c_skip * x_t + c_out * model_output
        return denoised

    def feed_data(self, data):
        self.data = self.set_device(data)

    def optimize_parameters(self):
        """
        Consistency Model 训练 - 改进版
        ✅ Consistency Loss: 确保不同时间步预测一致
        ✅ Random Fixed Point Loss: 在随机 sigma 处约束 f(x_0 + σ*ε) ≈ x_0
        """
        self.optG.zero_grad()
        
        batch_size = self.data['high'].shape[0]
        device = self.data['high'].device
        
        # =====================================================================
        # 1. Consistency Loss: 不同时间步的一致性
        # =====================================================================
        
        # 采样时间步 t_n 和 t_{n+k}
        indices = torch.randint(
            0, 
            self.N - self.time_step_gap_max, 
            (batch_size,), 
            device=device
        )
        gaps = torch.randint(
            self.time_step_gap_min, 
            self.time_step_gap_max + 1, 
            (batch_size,), 
            device=device
        )
        
        sigmas = self.get_karras_sigmas(self.N).to(device)
        t_n = sigmas[indices]
        t_n1 = sigmas[indices + gaps]
                
        # 从 high + noise 开始
        noise = torch.randn_like(self.data['high'])
        x_t = self.data['high'] + t_n.view(-1, 1, 1, 1) * noise
        
        # Target 模型预测
        with torch.no_grad():
            x_0_target = self.consistency_function(
                self.target_netG, x_t, t_n, self.data['low']
            )
            
            # 生成下一个时间步
            denoising_direction = (x_t - x_0_target) / (t_n.view(-1,1,1,1) + 1e-8)
            x_t_next = x_t + (t_n1 - t_n).view(-1, 1, 1, 1) * denoising_direction
            x_t_next = x_t_next.detach()
        
        # Student 在两个时间步预测
        pred_n = self.consistency_function(self.netG, x_t, t_n, self.data['low'])
        pred_n1 = self.consistency_function(self.netG, x_t_next, t_n1, self.data['low'])
        
        # Consistency Loss: 不同时间步预测一致
        snr = (self.sigma_data / t_n) ** 2
        weights = snr / (snr + 1.0)
        loss_per_sample = ((pred_n - pred_n1.detach()) ** 2).mean(dim=[1, 2, 3])
        consistency_loss = (loss_per_sample * weights).mean()
        
        # =====================================================================
        # =====================================================================
        # 2. ✅ Random Fixed Point Loss: 在随机 sigma 处约束
        # =====================================================================
        
        # 策略: 80% 样本集中在 σ_max 附近(一步生成的关键区域)
        #       20% 样本覆盖全范围(保持泛化能力)
        
        # 生成 batch 级别的随机选择
        use_large_sigma = torch.rand(batch_size, device=device) < 0.95
        
        # 方案1: 大 σ 采样 - 在 [0.7*σ_max, σ_max] 范围内 log-uniform
        log_sigma_max_tensor = torch.log(torch.tensor(self.sigma_max, device=device))
        log_sigma_min_large = torch.log(torch.tensor(0.95 * self.sigma_max, device=device))
        sigma_large = torch.exp(
            torch.rand(batch_size, device=device) * (log_sigma_max_tensor - log_sigma_min_large) + log_sigma_min_large
        )

        # 方案2: 全范围 log-uniform 采样
        log_sigma_min_tensor = torch.log(torch.tensor(self.sigma_min, device=device))
        sigma_full = torch.exp(
            torch.rand(batch_size, device=device) * (log_sigma_max_tensor - log_sigma_min_tensor) + log_sigma_min_tensor
        )
        
        # 混合两种采样策略
        sigma_random = torch.where(use_large_sigma, sigma_large, sigma_full)
        #消融
        #sigma_random =sigma_full
        
        # 在随机的 sigma 处,从 high + 噪声开始
        noise_fp = torch.randn_like(self.data['high'])
        x_noisy = self.data['high'] + sigma_random.view(-1, 1, 1, 1) * noise_fp
        
        # 预测应该恢复到 high
        pred_random = self.consistency_function(
            self.netG, 
            x_noisy,
            sigma_random, 
            self.data['low']
        )
        
        # Fixed Point Loss: f(x_0 + σ*ε, σ) ≈ x_0
        fixed_point_loss = torch.mean((pred_random - self.data['high']) ** 2)
            # =====================================================================
        # 3. 总损失
        # =====================================================================
        
        consistency_weight = 1.0      # 一致性
        fixed_point_weight = 0.3      # ✅ 随机固定点约束（降低权重避免干扰）
        
        total_loss = (
            consistency_weight * consistency_loss +
            fixed_point_weight * fixed_point_loss
        )
        
        # 反向传播
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.netG.parameters(), max_norm=1.0)
        self.optG.step()
        
        # 更新 EMA
        self._update_ema()
        self.current_step += 1
        
        # 记录日志
        self.log_dict['loss'] = total_loss.item()
        self.log_dict['consistency_loss'] = consistency_loss.item()
        self.log_dict['fixed_point_loss'] = fixed_point_loss.item()
        self.log_dict['avg_sigma_random'] = sigma_random.mean().item()  # ✅ 记录平均采样的 sigma

    def test(self, continous=False):
        """
        单步采样 - 修正版
        ✅ 从纯噪声开始，使用 sigma_max
        """
        self.netG.eval()
        with torch.no_grad():
            batch_size = self.data['low'].shape[0]
            device = self.data['low'].device
            
            # 从纯噪声开始
            noise = torch.randn_like(self.data['low'])
            x_init = self.sigma_max * noise#+self.data['low']
            
            # 使用 torch.full 创建 batch_size 长度的 sigma tensor
            sigma_max_tensor = torch.full((batch_size,), self.sigma_max, device=device)
            
            # 单步生成(直接预测 x_0)
            self.SR = self.consistency_function(
                self.netG, 
                x_init,
                sigma_max_tensor,
                self.data['low']
            )
            
            self.SR = torch.clamp(self.SR, -1.0, 1.0)
        self.netG.train()

    def test_multistep(self, steps=4):
        """
        多步采样 - 指数衰减版本（推荐）
        
        这个版本更符合 Karras 调度的思想：
        - sigma 按指数衰减
        - 保证第一步是 sigma_max，最后接近 sigma_min
        """
        self.netG.eval()
        with torch.no_grad():
            batch_size = self.data['low'].shape[0]
            device = self.data['low'].device
            
            # ========================================
            # 1. 生成指数衰减的 sigma 序列
            # ========================================
            # log 空间线性插值 = 原空间指数插值
            log_sigma_max = torch.log(torch.tensor(self.sigma_max))
            log_sigma_min = torch.log(torch.tensor(self.sigma_max*0.3))
            
            # 生成 log 空间的均匀序列
            log_sigmas = torch.linspace(log_sigma_max, log_sigma_min, steps)
            sigmas = torch.exp(log_sigmas).to(device)
            
            print(f"指数衰减 Sigma 序列: {sigmas.cpu().numpy()}")
            
            # ========================================
            # 2. 迭代去噪
            # ========================================
            noise = torch.randn_like(self.data['low'])
            x_t =  sigmas[0] * noise
            
            for i in range(steps):
                sigma_i = torch.full((batch_size,), sigmas[i].item(), device=device)
                x_0_pred = self.consistency_function(
                    self.netG, 
                    x_t, 
                    sigma_i, 
                    self.data['low']
                )
                
                if i < steps - 1:
                    noise = torch.randn_like(x_0_pred)
                    x_t = x_0_pred + sigmas[i+1] * noise
            
            self.SR = torch.clamp(x_0_pred, -1.0, 1.0)
        
        self.netG.train()
    def test_pure_noise(self, continous=False):
        """
        单步采样 - 纯噪声版本（与 test 相同）
        """
        return self.test(continous)

    def set_loss(self):
        """设置损失函数"""
        pass

    def get_current_log(self):
        return self.log_dict

    def get_current_visuals(self, sample=False):
        out_dict = OrderedDict()
        out_dict['DDPM'] = self.SR.detach().float().cpu()
        out_dict['low'] = self.data['low'].detach().float().cpu()
        out_dict['high'] = self.data['high'].detach().float().cpu()
        return out_dict

    def save_network(self, epoch, iter_step, best_psnr_flag=False):
        suffix = 'best' if best_psnr_flag else 'final'
        gen_path = os.path.join(
            self.opt['path']['checkpoint'], f'{suffix}_gen.pth')
        target_path = os.path.join(
            self.opt['path']['checkpoint'], f'{suffix}_target.pth')
        opt_path = os.path.join(
            self.opt['path']['checkpoint'], f'{suffix}_opt.pth')
        
        # 保存 student
        network = self.netG.module if isinstance(self.netG, nn.DataParallel) else self.netG
        torch.save(network.state_dict(), gen_path)
        
        # 保存 target
        target_network = self.target_netG.module if isinstance(self.target_netG, nn.DataParallel) else self.target_netG
        torch.save(target_network.state_dict(), target_path)
        
        # 保存优化器
        opt_state = {'epoch': epoch, 'iter': iter_step, 'optimizer': self.optG.state_dict()}
        torch.save(opt_state, opt_path)
        
        logger.info(f'Saved models to [{gen_path}]')

    def load_network(self):
        """加载预训练模型"""
        load_path = self.opt['path'].get('resume_state', None)
        
        if load_path is not None:
            logger.info(f'Loading pretrained model from [{load_path}]')
            
            if load_path.endswith('.pth'):
                base_path = load_path.replace('.pth', '')
                gen_path = f'{base_path}.pth' if not '_gen' in load_path else load_path
                target_path = f'{base_path.replace("_gen", "_target")}.pth' if '_gen' in load_path else None
            else:
                gen_path = f'{load_path}_gen.pth'
                target_path = f'{load_path}_target.pth'
            
            # 加载 student model
            if os.path.exists(gen_path):
                logger.info(f'Loading student model from [{gen_path}]')
                network = self.netG.module if isinstance(self.netG, nn.DataParallel) else self.netG
                state_dict = torch.load(gen_path, map_location=str(self.device))
                
                if 'module.' in list(state_dict.keys())[0]:
                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                
                network.load_state_dict(state_dict, strict=False)
                logger.info('Student model loaded successfully')
            
            # 加载 target model
            if target_path and os.path.exists(target_path):
                logger.info(f'Loading target model from [{target_path}]')
                target_network = self.target_netG.module if isinstance(self.target_netG, nn.DataParallel) else self.target_netG
                state_dict = torch.load(target_path, map_location=str(self.device))
                
                if 'module.' in list(state_dict.keys())[0]:
                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                
                target_network.load_state_dict(state_dict, strict=False)
                logger.info('Target model loaded successfully')
            else:
                logger.warning(f'Target model not found, copying from student model')
                self._copy_params(self.netG, self.target_netG)
            
            # 加载优化器状态（仅训练时）
            if self.opt['phase'] == 'train':
                opt_path = f'{load_path}_opt.pth' if not load_path.endswith('.pth') else load_path.replace('_gen.pth', '_opt.pth').replace('.pth', '_opt.pth')
                if os.path.exists(opt_path):
                    logger.info(f'Loading optimizer from [{opt_path}]')
                    opt_state = torch.load(opt_path, map_location=str(self.device))
                    self.optG.load_state_dict(opt_state['optimizer'])
                    self.begin_step = opt_state.get('iter', 0)
                    self.begin_epoch = opt_state.get('epoch', 0)
                    self.current_step = opt_state.get('iter', 0)
                    logger.info(f'Resuming from epoch {self.begin_epoch}, step {self.begin_step}')