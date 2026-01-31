
import math

class LatticeConfig:
    def __init__(self):
        self.width = 2.75          # 车宽 (m)
        self.length = 12.14        # 车长 (m)
        
        # 动力学极限
        self.max_accel = 1.0       # 最大加速度
        self.max_decel = -2.0      # 最大减速度
        # [关键调整] 最大曲率限制 (4WS 模式)
        self.max_curvature = 0.15  
        # 向心加速度上限，用于曲率限速软约束
        self.max_centripetal_accel = 2.0
        
        self.target_speed = 2    # 目标巡航速度 (3.5 m/s)
        
        # 采样时间 (预测视野)
        self.time_min = 4.0        # 最小预测时间
        self.time_max = 8.0        # 最大预测时间
        self.time_step = 0.5       # 时间步长
        
        # 横向采样 (Frenet d)
        self.d_road_w = 7.0        # 道路半宽
        self.sample_d_step = 0.25  # 横向采样步长
        
        # 纵向速度采样
        self.n_v_sample = 8        
        
        self.w_collision = 10000.0 # 碰撞 (绝对禁止)
        self.w_smoothness = 100.0  # 平滑性 (Jerk)
        self.w_lat_diff = 1.0      # 横向偏差
        self.w_efficiency = 0.5    # 效率 (低速优先)
        self.w_time = 0.1          # 时间成本
        self.w_curve_speed = 5.0  # 曲率限速软约束权重
        # 是否用“曲率限速后的目标速度”参与效率项 (软约束)
        self.use_curve_speed_target = True

        # 碰撞检测的半径冗余 (m)
        self.collision_margin = 0.0
        
        # ==========================================
        # 4. 系统性能
        # ==========================================
        self.max_candidates = 80   # keep top N candidates

        # Debug logging
        self.debug = True
        self.debug_speed_epsilon = 0.05
        self.debug_max_logs = 2
        # 允许投影 s 回退的距离，拼接模式建议设为 0.0
        self.frenet_backtrack_allow = 0.0



        
