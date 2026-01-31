import numpy as np
import math
from src.mpc import solve_mpc_kin_dyn_4dof

class LateralMPC:
    """
    横向路径跟踪控制器 (Intelligent Component)
    集成功能：
    1. 动态路径重采样与预瞄管理
    2. [节点 1] 模糊自适应权重推理引擎
    3. [节点 2] 实时控制流集成与动态权重注入
    """
    def __init__(self, params, dt=0.02):
        self.params = params
        self.dt = dt
        
        # --- 控制参数 ---
        self.delta_max = np.deg2rad(30.0)
        self.delta_rate_max = float(getattr(params, "delta_rate_max", np.deg2rad(30.0)))
        self.horizon = 80  # 预测步长
        
        # 预瞄距离参数
        self.Ld_k = 0.8
        self.Ld_b = 4.0
        self.Ld_min = 3.0
        self.Ld_max = 18.0
        
        # 路径提取参数
        self.ctrl_plan_max_points = 4000
        self.ctrl_plan_pad_factor = 1.5

        # --- MPC 基础权重配置 (Baseline) ---
        self.weights = {
            'Q_ey': 250.0,
            'Q_epsi': 600.0,
            'Q_beta': 20.0,
            'Q_r': 0.1,
            'R_df': 2.0,     
            'R_dr': 2.0,
            'R_delta_df': 10.0, 
            'R_delta_dr': 10.0, 
            'W_anti': 0.0,
            'W_crab': 0.0
        }

        # --- [节点 1] 模糊逻辑配置 ---
        self.fuzzy_output_centers = {
            'VS': 0.15,  # Very Small: 极端灵敏
            'S': 0.5,    # Small: 灵敏
            'M': 1.0,    # Medium: 标准
            'L': 4.0,    # Large: 增加阻尼
            'VL': 10.0   # Very Large: 强阻尼（极度平顺）
        }

    def compute(self, state: dict, full_plan: list, current_ctrl: dict) -> tuple:
        """
        核心计算接口 [已集成节点 2 动态权重逻辑]
        """
        if not full_plan:
            return 0.0, 0.0

        # 1. 提取局部参考路径 (包含重采样)
        local_plan, ref_info = self._extract_local_segment(state, full_plan, current_ctrl['U'])
        
        if not local_plan or len(local_plan) < self.horizon:
            return 0.0, 0.0

        # 2. 计算当前误差状态
        e_y, e_psi = self._calculate_errors(state, local_plan[0], ref_info)
        
        # 3. [节点 2 核心] 模糊自适应权重计算
        # 提取当前速度与曲率
        current_speed = current_ctrl.get('U', 0.0)
        # 获取当前点的曲率（从 local_plan 提取，若无则默认为 0）
        current_kappa = local_plan[0].get('k', 0.0)
        
        # 计算权重修正因子 lambda_r (基于 0-0.3m 偏差和 0-5m/s 车速)
        lambda_r = self._fuzzy_weight_tuning(e_y, current_kappa, current_speed)
        
        # 生成本周期使用的动态权重副本，避免污染原始 Baseline 权重
        active_weights = self.weights.copy()
        active_weights['R_df'] *= lambda_r
        active_weights['R_dr'] *= lambda_r
        # 同步调整转向变化率权重，确保在 lambda 增大时动作也变平缓
        active_weights['R_delta_df'] *= max(1.0, lambda_r * 0.5)
        active_weights['R_delta_dr'] *= max(1.0, lambda_r * 0.5)

        # 4. 组装 MPC 状态向量
        state_aug = {
            'x': state['x'],
            'y': state['y'],
            'psi': state['psi'],
            'e_y': e_y,
            'e_psi': e_psi,
            'beta': state['beta'],
            'r': state['r'],
        }

        # 5. 调用 QP 求解器 (传入动态计算的 active_weights)
        df, dr = solve_mpc_kin_dyn_4dof(
            state_aug=state_aug,
            ctrl=current_ctrl,
            params=self.params,
            plan=local_plan,
            dt=self.dt,
            H=self.horizon,
            **active_weights, 
            delta_max=self.delta_max,
            delta_rate_max=self.delta_rate_max,
            solver="osqp"
        )
        
        return df, dr

    def _get_membership(self, x, tri_params):
        """通用三角形隶属度函数"""
        a, b, c = tri_params
        if x <= a or x >= c: return 0.0
        if a < x <= b: return (x - a) / (b - a)
        if b < x < c: return (c - x) / (c - b)
        return 0.0

    def _fuzzy_weight_tuning(self, e_y, kappa, speed):
        """[节点 1] 模糊推理计算 (0-0.3m, 0-5m/s)"""
        e_y_abs = abs(e_y)
        k_abs = abs(kappa)
        v = np.clip(speed, 0.0, 5.0)

        # 隶属度区间定义
        mu_ey_s = self._get_membership(e_y_abs, [-0.02, 0.0, 0.08])
        mu_ey_m = self._get_membership(e_y_abs, [0.05, 0.15, 0.25])
        mu_ey_l = self._get_membership(e_y_abs, [0.15, 0.30, 0.60])

        mu_k_st = self._get_membership(k_abs, [-0.002, 0.0, 0.008])
        mu_k_ge = self._get_membership(k_abs, [0.005, 0.02, 0.04])
        mu_k_sh = self._get_membership(k_abs, [0.03, 0.08, 0.20])

        mu_v_lo = self._get_membership(v, [-0.5, 0.0, 2.0])
        mu_v_mi = self._get_membership(v, [1.5, 3.0, 4.0])
        mu_v_hi = self._get_membership(v, [3.5, 5.0, 6.5])

        # 规则推理
        num, den = 0.0, 1e-9
        w_urgent = max(mu_ey_l, mu_k_sh)
        num += w_urgent * self.fuzzy_output_centers['VS']
        den += w_urgent

        w_cruise = min(mu_v_hi, mu_k_st, mu_ey_s)
        num += w_cruise * self.fuzzy_output_centers['VL']
        den += w_cruise

        w_flex = min(mu_v_lo, mu_ey_m)
        num += w_flex * self.fuzzy_output_centers['S']
        den += w_flex

        if den < 1e-3: return 1.0
        return np.clip(num / den, 0.1, 10.0)

    def _extract_local_segment(self, state, full_plan, current_speed):
        """
        路径切片与重采样 [已优化曲率继承]
        """
        n = len(full_plan)
        if n < 2: return full_plan, None

        x, y = state['x'], state['y']
        best_i = 0
        best_d2 = float('inf')
        for i, p in enumerate(full_plan):
            d2 = (p['x'] - x)**2 + (p['y'] - y)**2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        
        U_mag = max(abs(current_speed), 1.0)
        L_prediction = U_mag * self.dt * self.horizon
        L_window = max(L_prediction * self.ctrl_plan_pad_factor, 4.5)
        
        current_len, end_i = 0.0, best_i
        while end_i < n - 1 and current_len < L_window:
            p, q = full_plan[end_i], full_plan[end_i + 1]
            current_len += math.hypot(q['x'] - p['x'], q['y'] - p['y'])
            end_i += 1
        
        raw_segment = full_plan[best_i : end_i + 2]
        if len(raw_segment) < 2: return raw_segment, {'base_index': best_i}

        x_raw, y_raw = np.array([p['x'] for p in raw_segment]), np.array([p['y'] for p in raw_segment])
        psi_raw = np.array([p['psi'] for p in raw_segment])
        
        dists = np.sqrt(np.diff(x_raw)**2 + np.diff(y_raw)**2)
        s_raw = np.zeros(len(x_raw))
        s_raw[1:] = np.cumsum(dists)
        
        target_ds = max(abs(current_speed), 0.1) * self.dt
        s_new = np.arange(0, int(self.horizon * 1.5) + 5) * target_ds
        s_new = s_new[s_new <= s_raw[-1]]

        new_x, new_y = np.interp(s_new, s_raw, x_raw), np.interp(s_new, s_raw, y_raw)
        new_psi = np.interp(s_new, s_raw, np.unwrap(psi_raw))
        
        resampled_plan = []
        for i in range(len(new_x)):
            resampled_plan.append({
                'x': float(new_x[i]), 
                'y': float(new_y[i]), 
                'psi': float(new_psi[i]),
                'k': raw_segment[0].get('k', 0.0) # 关键：继承曲率用于模糊逻辑
            })
            
        return resampled_plan, {'base_index': best_i}

    def _calculate_errors(self, state, ref_point, info):
        psi_ref = ref_point.get('psi', 0.0)
        dx, dy = state['x'] - ref_point['x'], state['y'] - ref_point['y']
        e_y = -dx * math.sin(psi_ref) + dy * math.cos(psi_ref)
        e_psi = (psi_ref - state['psi'] + math.pi) % (2 * math.pi) - math.pi
        return e_y, e_psi