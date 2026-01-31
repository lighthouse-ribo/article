import numpy as np
from typing import List, Dict, Tuple, Optional
from src.vehicle.twodof import derivatives as deriv_2dof

# --- 尝试导入求解器库 ---
try:
    import cvxpy as cp
    _HAS_CVXPY = True
except Exception:
    cp = None
    _HAS_CVXPY = False
try:
    import osqp
    import scipy.sparse as sp
    _HAS_OSQP = True
except Exception:
    osqp = None
    sp = None
    _HAS_OSQP = False

_OSQP_CACHE = {}

def _get_osqp_cache(H: int, nu: int, has_rate: bool, has_abs: bool) -> dict:
    """缓存 OSQP 矩阵结构，避免每帧重复创建稀疏矩阵"""
    key = (H, nu, bool(has_rate), bool(has_abs))
    cached = _OSQP_CACHE.get(key)
    if cached is not None:
        return cached
    n = H * nu
    # 构建约束矩阵 A (包含 delta_u 和 u_accumulate)
    if has_rate and has_abs:
        I = sp.eye(n, format="csc") # 增量约束
        S = sp.kron(sp.tril(np.ones((H, H))), sp.eye(nu), format="csc") # 累积量约束
        A = sp.vstack([I, S], format="csc")
    elif has_rate:
        S = None
        A = sp.eye(n, format="csc")
    elif has_abs:
        S = sp.kron(sp.tril(np.ones((H, H))), sp.eye(nu), format="csc")
        A = S
    else:
        S = None
        A = sp.csc_matrix((0, n))
    cached = {"A": A, "S": S, "solver": None}
    _OSQP_CACHE[key] = cached
    return cached

def nearest_plan_index(plan: List[Dict[str, float]], x: float, y: float) -> int:
    if not plan:
        return 0
    best_i = 0
    best_d = float("inf")
    for i, p in enumerate(plan):
        dx = float(p.get('x', 0.0)) - x
        dy = float(p.get('y', 0.0)) - y
        d = dx * dx + dy * dy
        if d < best_d:
            best_d = d
            best_i = i
    return best_i

# --- 核心动力学与线性化 (保持不变) ---

def get_kin_dyn_4dof_derivatives(x_aug, u, params, U, r_ref):
    e_y, e_psi, beta, r = float(x_aug[0]), float(x_aug[1]), float(x_aug[2]), float(x_aug[3])
    df, dr = float(u[0]), float(u[1])
    
    e_y_dot = U * (beta - e_psi)
    e_psi_dot = -r + r_ref

    x_dyn = np.array([beta, r])
    d = deriv_2dof(x_dyn, df, dr, params)
    beta_dot, r_dot = float(d["xdot"][0]), float(d["xdot"][1])
    
    return np.array([e_y_dot, e_psi_dot, beta_dot, r_dot])

def linearize_kin_dyn_4dof(params, x0_aug, u0, dt, U, r_ref_k):
    base = get_kin_dyn_4dof_derivatives(x0_aug, u0, params, U, r_ref_k)
    xdot0 = np.array(base, dtype=float)
    
    nx = 4
    nu = 2
    A = np.zeros((nx, nx), dtype=float)
    B = np.zeros((nx, nu), dtype=float)
    eps_x = 1e-4
    eps_u = 1e-3

    for j in range(nx):
        x_eps = np.array(x0_aug, dtype=float)
        x_eps[j] += eps_x
        xdot_eps = get_kin_dyn_4dof_derivatives(x_eps, u0, params, U, r_ref_k)
        A[:, j] = (xdot_eps - xdot0) / eps_x
        
    for j in range(nu):
        u_eps = np.array(u0, dtype=float)
        u_eps[j] += eps_u
        xdot_eps = get_kin_dyn_4dof_derivatives(x0_aug, u_eps, params, U, r_ref_k)
        B[:, j] = (xdot_eps - xdot0) / eps_u
        
    A_d = np.eye(nx) + A * float(dt)
    B_d = B * float(dt)
    return A_d, B_d

# --- MPC 求解器 (核心升级部分) ---

def solve_mpc_kin_dyn_4dof(
    state_aug: Dict[str, float],
    ctrl: Dict[str, float],
    params,
    plan: List[Dict[str, float]],
    dt: float,
    H: int = 10,
    Q_ey: float = 10.0,
    Q_epsi: float = 5.0,
    Q_beta: float = 0.1,
    Q_r: float = 0.1,
    R_df: float = 0.5,
    R_dr: float = 0.5,
    R_delta_df: float = 1.0, 
    R_delta_dr: float = 1.0,
    W_anti: float = 0.0,   # 默认为0，不改变策略
    W_crab: float = 0.0,   # 默认为0，不改变策略
    crab_epsi_thresh: float = 0.087,
    crab_ey_thresh: float = 0.5,
    delta_max: Optional[float] = None,
    delta_rate_max: Optional[float] = None, # 关键参数：转向速率约束
    solver: str = "osqp",
) -> Tuple[float, float]:
    
    if not plan:
        return float(ctrl.get('delta_f', 0.0)), float(ctrl.get('delta_r', 0.0))
    
    solver = (solver or "osqp").lower()
    
    # 计算单步最大增量 (rad) = rate (rad/s) * dt (s)
    delta_rate_step_max = None
    if delta_rate_max is not None:
        delta_rate_step_max = float(delta_rate_max) * float(dt)

    # --- 1. 构建增量式状态 (6维) ---
    x0_phys = np.array([
        float(state_aug.get('e_y', 0.0)),
        float(state_aug.get('e_psi', 0.0)),
        float(state_aug.get('beta', 0.0)),
        float(state_aug.get('r', 0.0))
    ], dtype=float)
    
    # 上一时刻控制量
    df0 = float(ctrl.get('delta_f', ctrl.get('df', 0.0)))
    dr0 = float(ctrl.get('delta_r', ctrl.get('dr', 0.0)))
    u_prev = np.array([df0, dr0], dtype=float)
    
    xi0 = np.concatenate([x0_phys, u_prev]) 

    # --- 2. 提取参考轨迹 ---
    def wrap(a: float) -> float:
        return float((a + np.pi) % (2*np.pi) - np.pi)
    
    x = float(state_aug.get('x', 0.0))
    y = float(state_aug.get('y', 0.0))
    psi0 = float(state_aug.get('psi', 0.0))
    U_signed = float(params.U) 
    
    base_i = nearest_plan_index(plan, x, y)
    i_start = min(base_i + 1, len(plan) - 1)
    r_ref_seq = np.zeros(H, dtype=float)
    n_plan = len(plan)
    
    # 简化的曲率计算
    def seg_psi(i: int) -> float:
        a = plan[i]
        b = plan[i + 1]
        dx_i = float(b['x'] - a['x']); dy_i = float(b['y'] - a['y'])
        ds_i = float(np.hypot(dx_i, dy_i))
        return float(np.arctan2(dy_i, dx_i)) if ds_i > 1e-6 else float(a.get('psi', psi0))

    for k in range(H):
        idx_center = min(n_plan - 2, i_start + k)
        j_prev = max(0, idx_center - 1)
        j_next = min(n_plan - 2, idx_center + 1)
        psi_a = seg_psi(j_prev); psi_b = seg_psi(j_next)
        dpsi = wrap(psi_b - psi_a)
        ds_a = float(np.hypot(plan[j_prev + 1]['x'] - plan[j_prev]['x'], plan[j_prev + 1]['y'] - plan[j_prev]['y']))
        ds_b = float(np.hypot(plan[j_next + 1]['x'] - plan[j_next]['x'], plan[j_next + 1]['y'] - plan[j_next]['y']))
        ds_avg = max(1e-6, 0.5 * (ds_a + ds_b))
        r_ref_seq[k] = float(U_signed * (dpsi / ds_avg))

    # --- 3. LTV 模型 ---
    nx_phys = 4
    nu = 2
    nx_aug = nx_phys + nu
    
    A_list = []
    B_list = []
    
    for k in range(H):
        x_op = np.array([0.0, 0.0, 0.0, r_ref_seq[k]]) 
        u_op = np.zeros(nu) 
        A_k_phys, B_k_phys = linearize_kin_dyn_4dof(params, x_op, u_op, dt, U_signed, r_ref_seq[k])
        
        A_aug_k = np.eye(nx_aug)
        A_aug_k[:nx_phys, :nx_phys] = A_k_phys
        A_aug_k[:nx_phys, nx_phys:] = B_k_phys
        
        B_aug_k = np.zeros((nx_aug, nu))
        B_aug_k[:nx_phys, :] = B_k_phys
        B_aug_k[nx_phys:, :] = np.eye(nu)
        
        A_list.append(A_aug_k)
        B_list.append(B_aug_k)

    # --- 4. 预测方程 ---
    Phi = np.zeros((H * nx_aug, nx_aug), dtype=float)
    Tm = np.zeros((H * nx_aug, H * nu), dtype=float)
    curr_phi = np.eye(nx_aug)
    
    for k in range(H):
        A_k = A_list[k]
        B_k = B_list[k]
        next_phi = A_k @ curr_phi
        Phi[k*nx_aug:(k+1)*nx_aug, :] = next_phi
        Tm[k*nx_aug:(k+1)*nx_aug, k*nu:(k+1)*nu] = B_k
        if k > 0:
            prev_row_block = Tm[(k-1)*nx_aug:k*nx_aug, :]
            Tm[k*nx_aug:(k+1)*nx_aug, :] += A_k @ prev_row_block
        curr_phi = next_phi

    # --- 5. 权重构建 ---
    # 包含了自适应权重逻辑，但如果 W_anti/W_crab 为 0 则退化为普通逻辑
    Qh = np.zeros((H * nx_aug, H * nx_aug), dtype=float)
    Rh = np.zeros((H * nu, H * nu), dtype=float)
    
    K_curve_gain = 20.0
    K_err_gain = 2.0
    current_lat_err = abs(x0_phys[0])
    
    crab_mode = (abs(x0_phys[1]) < crab_epsi_thresh) and (abs(x0_phys[0]) > crab_ey_thresh)

    for k in range(H):
        # 简单的自适应逻辑：弯道和误差大时增加权重
        u_safe = max(abs(U_signed), 1.0)
        kappa_k = abs(r_ref_seq[k] / u_safe)
        adapt_factor = 1.0 + (K_curve_gain * kappa_k) + (K_err_gain * current_lat_err)
        
        Q_ey_k = Q_ey * adapt_factor
        Q_epsi_k = Q_epsi * adapt_factor
        
        Q_u_scale = 1.0 / (adapt_factor ** 0.5) 
        Q_df_k = R_df * Q_u_scale
        Q_dr_k = R_dr * Q_u_scale

        R_delta_scale = 1.0 / (adapt_factor ** 0.5)
        R_ddf_k = R_delta_df * R_delta_scale
        R_ddr_k = R_delta_dr * R_delta_scale

        Qk = np.diag([Q_ey_k, Q_epsi_k, Q_beta, Q_r, Q_df_k, Q_dr_k])
        
        # 策略逻辑 (如果 W_anti/crab 为 0，则不生效)
        if W_anti > 0.0 and not crab_mode:
            Qk[4, 4] += W_anti; Qk[5, 5] += W_anti; Qk[4, 5] += W_anti; Qk[5, 4] += W_anti
        if W_crab > 0.0 and crab_mode:
            Qk[4, 4] += W_crab; Qk[5, 5] += W_crab; Qk[4, 5] -= W_crab; Qk[5, 4] -= W_crab
            
        Rk = np.diag([R_ddf_k, R_ddr_k])
        if W_anti > 0.0 and not crab_mode:
            Rk += W_anti * np.array([[1.0, 1.0], [1.0, 1.0]])
        if W_crab > 0.0 and crab_mode:
            Rk += W_crab * np.array([[1.0, -1.0], [-1.0, 1.0]])
        
        Qh[k*nx_aug:(k+1)*nx_aug, k*nx_aug:(k+1)*nx_aug] = Qk
        Rh[k*nu:(k+1)*nu, k*nu:(k+1)*nu] = Rk

    # --- 6. 参考目标 ---
    Xref = np.zeros(H * nx_aug, dtype=float)
    for k in range(H):
        Xref[k*nx_aug + 3] = r_ref_seq[k] # 只有横摆角速度有目标

    # --- 7. QP 求解 ---
    Hmat = Tm.T @ Qh @ Tm + Rh
    fvec = (Phi @ xi0 - Xref).T @ Qh @ Tm
    fvec = np.asarray(fvec, dtype=float).reshape(-1)

    dU_seq = None
    if solver == "osqp" and _HAS_OSQP:
        Hsym = 0.5 * (Hmat + Hmat.T)
        n = H * nu
        has_rate = delta_rate_step_max is not None
        has_abs = delta_max is not None
        
        cache = _get_osqp_cache(H, nu, has_rate, has_abs)
        P = sp.triu(sp.csc_matrix(Hsym))
        q = fvec
        
        # 约束构建
        l, u = np.zeros(0), np.zeros(0)
        
        # 1. 速率约束 (Incremental Constraints)
        if has_rate:
            l_rate = -float(delta_rate_step_max) * np.ones(n, dtype=float)
            u_rate = float(delta_rate_step_max) * np.ones(n, dtype=float)
            l = l_rate
            u = u_rate
            
        # 2. 幅值约束 (Absolute Constraints) - 需要结合 u_prev
        if has_abs:
            u_prev_tile = np.tile(u_prev, H)
            l_abs = -float(delta_max) - u_prev_tile
            u_abs = float(delta_max) - u_prev_tile
            if has_rate:
                l = np.concatenate([l, l_abs])
                u = np.concatenate([u, u_abs])
            else:
                l, u = l_abs, u_abs

        try:
            solver_osqp = cache.get("solver")
            if solver_osqp is None:
                solver_osqp = osqp.OSQP()
                solver_osqp.setup(P=P, q=q, A=cache["A"], l=l, u=u, verbose=False, warm_start=True, polish=False)
                cache["solver"] = solver_osqp
            else:
                solver_osqp.update(Px=P.data, q=q, l=l, u=u)
            
            res = solver_osqp.solve()
            if res.info.status_val in (1, 2) and res.x is not None:
                dU_seq = np.array(res.x, dtype=float).reshape(-1)
        except Exception:
            dU_seq = None

    # --- 兜底策略: 如果 QP 失败或不可用，回退到无约束求解 ---
    if dU_seq is None:
        try:
            dU_seq = np.linalg.solve(Hmat, -fvec)
        except np.linalg.LinAlgError:
            dU_seq = np.linalg.pinv(Hmat) @ -fvec

    # --- 8. 输出 ---
    d_df = float(dU_seq[0])
    d_dr = float(dU_seq[1])
    
    # 手动应用速率限制 (为了兜底)
    if delta_rate_step_max is not None:
        d_df = float(np.clip(d_df, -delta_rate_step_max, delta_rate_step_max))
        d_dr = float(np.clip(d_dr, -delta_rate_step_max, delta_rate_step_max))
    
    df_cmd = u_prev[0] + d_df
    dr_cmd = u_prev[1] + d_dr
    
    if delta_max is not None:
        df_cmd = float(np.clip(df_cmd, -delta_max, delta_max))
        dr_cmd = float(np.clip(dr_cmd, -delta_max, delta_max))
        
    return df_cmd, dr_cmd