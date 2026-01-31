import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import math
from pathlib import Path

# ==========================================
# 1. 环境配置
# ==========================================
def setup_path():
    current_file = Path(__file__).resolve()
    root_path = current_file.parent
    found = False
    for _ in range(3):
        if (root_path / "src").exists():
            found = True
            break
        root_path = root_path.parent
    if not found:
        root_path = current_file.parent
    if str(root_path) not in sys.path:
        sys.path.insert(0, str(root_path))
    print(f"[System] Root: {root_path}")

setup_path()

try:
    from src.vehicle.threedof import Vehicle3DOF, State3DOF, derivatives_dfdr, control_4ws
    from src.vehicle.params import VehicleParams
    # [核心修改] 引入 MainController，确保测试的是完整的控制栈
    from src.control.controller import MainController
except ImportError as e:
    print(f"[Error] Import failed: {e}")
    sys.exit(1)

# ==========================================
# 2. 轨迹生成 (五次多项式) - 保持不变
# ==========================================
class QuinticPolynomial:
    def __init__(self, xs, vxs, axs, xe, vxe, axe, T):
        self.a0 = xs
        self.a1 = vxs
        self.a2 = axs / 2.0
        A = np.array([
            [T ** 3, T ** 4, T ** 5],
            [3 * T ** 2, 4 * T ** 3, 5 * T ** 4],
            [6 * T, 12 * T ** 2, 20 * T ** 3]
        ])
        b = np.array([
            xe - self.a0 - self.a1 * T - self.a2 * T ** 2,
            vxe - self.a1 - 2 * self.a2 * T,
            axe - 2 * self.a2
        ])
        try:
            x = np.linalg.solve(A, b)
            self.a3, self.a4, self.a5 = x[0], x[1], x[2]
        except np.linalg.LinAlgError:
            self.a3 = self.a4 = self.a5 = 0

    def calc_point(self, t):
        return self.a0 + self.a1 * t + self.a2 * t ** 2 + \
               self.a3 * t ** 3 + self.a4 * t ** 4 + self.a5 * t ** 5

def generate_global_reference(total_dist=300, step=0.1):
    """生成高难度 S 型测试轨迹"""
    plan = []
    
    # --- 关键路点 ---
    x0, y0 = 0.0, 0.0
    x1, y1 = 60.0, 0.0   
    x2, y2 = 100.0, 7.0  # 增加幅度到 7m，测试大幅度转向
    x3, y3 = 150.0, -5.0 # 反向大幅度切换
    x4, y4 = 250.0, -5.0 
    
    poly1 = QuinticPolynomial(y1, 0, 0, y2, 0, 0, x2 - x1)
    poly2 = QuinticPolynomial(y2, 0, 0, y3, 0, 0, x3 - x2)
    
    print(f"[Map] 生成测试轨迹: (0,0)->({x1},{y1})->({x2},{y2})->({x3},{y3})")

    for x in np.arange(0, total_dist, step):
        y, dy = 0.0, 0.0
        if x < x1:
            y = y1; dy = 0.0
        elif x < x2:
            dx = x - x1
            y = poly1.calc_point(dx)
            dy = (poly1.calc_point(dx + 0.01) - poly1.calc_point(dx)) / 0.01
        elif x < x3:
            dx = x - x2
            y = poly2.calc_point(dx)
            dy = (poly2.calc_point(dx + 0.01) - poly2.calc_point(dx)) / 0.01
        else:
            y = y3; dy = 0.0
        
        plan.append({
            'x': x, 'y': y, 'psi': math.atan(dy),
            'v': 0.0, 'a': 0.0, 'kappa': 0.0 
        })
    return plan

# ==========================================
# 3. 主测试逻辑
# ==========================================
def main():
    # --- [关键参数] 必须保持一致 ---
    DT = 0.02          # 仿真步长 (秒)
    TARGET_SPEED = 10.0 / 3.6  # 2.78 m/s
    SIM_TIME = 60.0
    
    # --- 初始化 ---
    params = VehicleParams()
    vp = Vehicle3DOF() 
    
    # [核心修改] 实例化 MainController (自动管理内部 PID 和 MPC)
    controller = MainController(params, dt=DT)
    controller.reset() 
    
    global_plan = generate_global_reference(total_dist=300, step=0.2)
    
    # 初始状态
    sim_state = State3DOF(
        x=0.0, y=0.0, 
        vx=TARGET_SPEED, vy=0.0, 
        psi=0.0, r=0.0
    )
    
    log = {'x': [], 'y': [], 'steer': [], 'ref_y': [], 'err_y': [], 'steer_rate': []}
    
    # 初始化控制指令状态
    current_ctrl = {'U': TARGET_SPEED, 'df': 0.0, 'dr': 0.0, 'ax': 0.0, 'delta_f': 0.0, 'delta_r': 0.0}
    
    print(f"开始测试 | DT={DT}s | Speed={TARGET_SPEED*3.6:.1f} km/h")
    
    for t in np.arange(0, SIM_TIME, DT):
        if sim_state.x > 240:
            break
            
        # 1. 状态构建 (MainController 需要 'speed' 字段)
        speed_mag = math.hypot(sim_state.vx, sim_state.vy)
        beta_val = math.atan2(sim_state.vy, sim_state.vx) if abs(sim_state.vx) > 0.1 else 0.0
        
        state_dict = {
            'x': sim_state.x, 'y': sim_state.y, 'psi': sim_state.psi,
            'speed': speed_mag, 'v': speed_mag, 'r': sim_state.r, 'beta': beta_val
        }
        
        # 更新 current_ctrl 中的速度，供控制器计算预瞄和滤波使用
        current_ctrl['U'] = speed_mag
        
        # 2. [核心修改] 调用 MainController 并解析字典返回
        # 这确保了 controller.py 中的所有逻辑（包括 find_nearest_index 等）都被执行
        ctrl_output = controller.compute(state_dict, global_plan, current_ctrl)
        
        df_cmd = ctrl_output['df']
        dr_cmd = ctrl_output['dr']
        # 注意: 即使测试脚本强制恒速，MainController 内部的纵向计算 (ax) 此时也在正常运行
        # 这样能验证代码是否有报错
        
        # 记录指令，供下一帧使用 (增量式控制的关键)
        current_ctrl['df'] = df_cmd
        current_ctrl['dr'] = dr_cmd
        current_ctrl['delta_f'] = df_cmd
        current_ctrl['delta_r'] = dr_cmd
            
        # 3. 动力学更新 (Vehicle Plant)
        ds, _ = derivatives_dfdr(sim_state, df_cmd, dr_cmd, vp, Fx_f_pure=0.0, Fx_r_pure=0.0)
        
        sim_state.vx += ds[0] * DT
        sim_state.vy += ds[1] * DT
        sim_state.r  += ds[2] * DT
        sim_state.x  += ds[3] * DT
        sim_state.y  += ds[4] * DT
        sim_state.psi += ds[5] * DT
        
        # 强制恒速 (因为本测试专注于横向跟踪能力)
        sim_state.vx = TARGET_SPEED 
        
        # 4. 记录数据
        # 寻找最近点用于画图
        min_d = float('inf')
        ref_y = 0.0
        start_idx = int(sim_state.x / 0.2) 
        search_range = 50
        for i in range(max(0, start_idx - search_range), min(len(global_plan), start_idx + search_range)):
            p = global_plan[i]
            d = (p['x'] - sim_state.x)**2 + (p['y'] - sim_state.y)**2
            if d < min_d:
                min_d = d
                ref_y = p['y']

        log['x'].append(sim_state.x)
        log['y'].append(sim_state.y)
        log['steer'].append(df_cmd)
        log['ref_y'].append(ref_y)
        log['err_y'].append(sim_state.y - ref_y)
        
        if len(log['steer']) > 1:
            rate = (log['steer'][-1] - log['steer'][-2]) / DT
            log['steer_rate'].append(rate)
        else:
            log['steer_rate'].append(0.0)
        
        if len(log['x']) % 20 == 0:
             print(f"T={t:.2f} | X={sim_state.x:.1f} | ErrY={sim_state.y - ref_y:.3f} | Steer={np.degrees(df_cmd):.2f} deg")

    # ==========================================
    # 4. 绘图 (完全保持原样)
    # ==========================================
    plt.figure(figsize=(12, 10))
    
    plt.subplot(4, 1, 1)
    plt.plot(log['x'], log['ref_y'], 'k--', label='Ref')
    plt.plot(log['x'], log['y'], 'r-', linewidth=2, label='MPC (MainController)')
    plt.ylabel('Y [m]')
    plt.title(f'Lateral Tracking (MainController Integration, Rate Limit 30deg/s, DT={DT}s)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(4, 1, 2)
    plt.plot(log['x'], log['err_y'])
    plt.ylabel('Error Y [m]')
    plt.grid(True)
    
    plt.subplot(4, 1, 3)
    plt.plot(log['x'], np.degrees(log['steer']))
    plt.ylabel('Steer [deg]')
    plt.grid(True)
    
    plt.subplot(4, 1, 4)
    plt.plot(log['x'], np.degrees(log['steer_rate']), 'g-')
    plt.axhline(y=30, color='r', linestyle='--')
    plt.axhline(y=-30, color='r', linestyle='--')
    plt.ylabel('Steer Rate [deg/s]')
    plt.xlabel('X [m]')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()