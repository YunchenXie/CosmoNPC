# Sugiyama 双谱的有限壳宽响应（FSR）

[English](fsr.md) · [配置说明](../README.md#choosing-the-sn3-estimator)

设置 `shotnoise_mode="fsr"` 可计算 $\left.S_{\ell_1\ell_2L}\right|_{i=j\ne k}$（SN3）。当前 Box 与 survey 均支持 $000$、$202$ 和 $220$。第 5 节介绍尚未启用的扩展。

## 1. 构型与分派

先按 CosmoNPC 的 `validate_sugi_poles` 检查 $\lambda=(\ell_1,\ell_2,L)$。要求 $\ell_1\ge\ell_2$、$\ell_1-\ell_2\le L\le\ell_1+\ell_2$，且 $L$ 和 $\ell_1+\ell_2+L$ 均为偶数。非法输入直接拒绝。对其余合法构型，若需要计算 SN3（`aaa`、`aab`），由 rank 0 发出警告，所有进程回退到 `ana`。输出字段 `shotnoise_mode_used` 记录实际方法。对 `aba`、`abb` 和 `abc`，SN3 为零，该字段为 `None`。

| 构型 | 内层积分 | 完整矩阵中的几何响应 |
|---|---|---|
| $000$ | 面积差 | 对称，可只算上三角 |
| $202$ | 换元后积分 $P_2$ | 有序，两个方向都要算 |
| $220$ | 二阶矩，含对数项 | 对称，可只算上三角 |

角动量排序与 bin 排序是两件事。$202$ 的四极权重作用在第一条边上，通常 $\mathcal R_{202}^{ab}\ne\mathcal R_{202}^{ba}$。几何响应的对称性也不能直接推广到不同示踪体的完整双谱。

## 2. 径向权重和归一化

使用立方盒和完整复数网格，并满足 $2k_{\max}<k_{\rm Nyq}$。FSR 对外壳方向做连续平均。如果某个 bin 内的 Fourier 模式很少，可与 `fft` 对照，评估离散角向采样的影响。

令 $\mathbf k_1+\mathbf k_2+\mathbf k_3=0$，三边长度分别为 $p,q,s$。外壳 $a=[a_-,a_+)$、$b=[b_-,b_+)$，定义 $J_a=\int_a p^2\,dp=(a_+^3-a_-^3)/3$，$J_b$ 同理。用 $K_\lambda$ 表示论文中的角核 $q_\lambda$。

固定 $p,q$ 时，两边夹角的余弦 $w$ 服从均匀分布，$dw/2=s\,ds/(2pq)$。再按两壳体积平均，提出第三边的径向测度 $s^2ds$，得到每个模式的权重

$$
\mathcal R_\lambda^{ab}(s)=\frac{1}{2sJ_aJ_b}
\int_a p\,dp\int_b q\,dq\,
\mathbf 1_{\{|p-q|\le s\le p+q\}}K_\lambda(p,q,s),\qquad s>0.
$$

对每个实际半径 $s_j$，记 $N_j$ 为模式数，$T_L(s_j)$ 为原估计器的投影源场 $\operatorname{Re}\mathcal Q_L$ 在该半径上的**和**。沿用已有自配对扣除、网格补偿及星表归一化 $I$。

$$
D_{ab}=\sum_j N_j\mathcal R_{000}^{ab}(s_j),\qquad
W_{ab,j}=\frac{\mathcal R_\lambda^{ab}(s_j)}{D_{ab}},\qquad
\left.\widehat S_\lambda^{ab}\right|_{i=j\ne k}
=\frac{H_\lambda N_\lambda}{I}\sum_j W_{ab,j}T_L(s_j).
$$

这里 $H_\lambda$ 是下排全零的 Wigner $3j$ 符号，$N_\lambda=(2\ell_1+1)(2\ell_2+1)(2L+1)$。按 Racah 归一化，$H_\lambda N_\lambda$ 对 $000,202,220$ 依次为 $1,5\sqrt5,5\sqrt5$。

- 启用内存缓存时，每个进程只缓存自己负责的 $\mathcal R_\lambda$ 响应行和对应的 $D_{ab}$。两者分开保存，先点乘再除以分母，保持原有运算顺序。full 模式计算所有有序壳对。分母始终用 $000$，并检查 $D_{ab}>0$。
- 每个 mock 对每种源场只累加一次 $T_L$，再做矩阵乘法。$T_L$ 已含模式数，响应已含逆半径，不再额外乘 $N_j$ 或除以 $s_j$。

### 可选的几何缓存

默认关闭。设置 `fsr_cache=True` 同时启用内存与硬盘缓存，设置 `"memory"` 或 `"disk"` 只启用指定的一层。参见[配置示例](../README.md#reusing-fsr-weights-across-mocks)。几何签名包括算法及格式版本、网格维数、盒边长、精确的分箱边界、多极矩、积分阶数、全局半径及模式数。修改响应或归一化时，需更新 [s3_fsr_cache.py](../src/cosmonpc/s3_fsr_cache.py) 中的 `_VERSION`。

内存键还包含输出模式、MPI 进程编号、进程总数和硬盘目录。每个进程最多保留八张表，数组总量上限为 128 MiB，优先淘汰最久未使用的表。超限单表逐行计算。每次调用仍按相同顺序归约模式数和当前 mock 的径向源场。在各进程调用 `cosmonpc.s3_fsr.clear_fsr_cache()` 可释放内存。

硬盘默认目录为 `./.cosmonpc_cache/fsr`。每种几何参数对应一个子目录，每个有序壳对对应一个二进制文件，编号为从零开始的 $iN_{\rm bin}+j$，不依赖 MPI 分解。文件先存覆盖键与内容的 SHA-256 校验值，再用小端 float64 存储响应行和分母。损坏或不完整的行会重新计算。支持 POSIX 字节范围锁时，进程按行加锁，写完后原子重命名。等待超时或读写失败时回退到本地计算。并发任务请使用支持共享锁和原子重命名的文件系统，待所有任务退出后再清理目录。

## 3. 统一积分域

**先处理原点。** 令 $q=p+st$。当 $s\to0^+$，$dq=s\,dt$ 抵消 $1/s$，重叠区内的角平均只保留 $L=0$。令 $J_{a\cap b}=\int_{a\cap b}p^2dp$，空交集取零。

$$
\mathcal R_\lambda^{ab}(0)=
\frac{\delta_{L0}\delta_{\ell_1\ell_2}}{\sqrt{2\ell_1+1}}\frac{J_{a\cap b}}{J_aJ_b}.
$$

对 $s>0$，先排除 $s\le\max(0,a_--b_+,b_--a_+)$ 和 $s\ge a_++b_+$。其余半径按以下边界积分，$l,h$ 分别表示内层下界和上界。

$$
\begin{aligned}
p_{\min}&=\max(a_-,s-b_+,b_--s), &p_{\max}&=\min(a_+,s+b_+),\\
l&=\max(b_-,|p-s|), &h&=\min(b_+,p+s),\\
D&=(h-l)(h+l), &I_\lambda(p,s)&=\int_l^h qK_\lambda(p,q,s)\,dq .
\end{aligned}
$$

1. 在 $[p_{\min},p_{\max}]$ 内插入 $s$ 及 $s+b_\pm,s-b_\pm,b_\pm-s$，排序去重。每段内 $l,h$ 都是一次函数或常数。
2. 跳过零宽段和 $h\le l$ 的空区间，再生成节点。当前实现外层每段用 32 点 Gauss–Legendre。将各段的 $pI_\lambda$ 积分相加，最后除以 $2sJ_aJ_b$。
3. 建议将所有长度除以 $A=a_++b_+$，用缩放后的边界重算 $J_a,J_b$，最终响应乘 $A^{-3}$。窄壳用立方差的因式分解计算 $J$。

## 4. 三个生产候选构型

### $000$

$$
K_{000}=1,\qquad I_{000}=D/2 .
$$

分段后 $pD/2$ 至多三次，外层两点 Gauss–Legendre 即可精确积分。当前实现仍用通用的 32 点，切换前可用 $a=b=[0,1)$ 验证 $\mathcal R_{000}(0)=3$、$\mathcal R_{000}(1)=15/16$。

### $202$

取 $u=(p^2+s^2-q^2)/(2ps)=-\cos\theta_{13}$，则 $q\,dq=-ps\,du$。令 $x=u(l)$、$y=u(h)$，由 $x-y=D/(2ps)$ 得

$$
K_{202}=\frac{P_2(u)}{\sqrt5},\qquad
I_{202}=\frac{ps}{\sqrt5}\int_y^x P_2(u)\,du
=\frac{D}{4\sqrt5}(x^2+xy+y^2-1).
$$

若 $l=|p-s|$，直接置 $x=1$。若 $h=p+s$，置 $y=-1$。两者同时成立时积分为零。计算其余端点时，按较近的两边将分子写为 $(p-q)(p+q)+s^2$ 或 $(s-q)(s+q)+p^2$。只修正舍入导致的轻微越界。

### $220$

令 $c=(s-p)(s+p)$，$w=(c-q^2)/(2pq)$。展开 $P_2(w)$ 后，$q w^2$ 的三项分别正比于 $1/q,q,q^3$，故

$$
K_{220}=\frac{P_2(w)}{\sqrt5},\qquad
I_{220}=\frac{1}{\sqrt5}\left[
\frac{3}{8p^2}\left(c^2\log\frac hl-cD+\frac{D(h^2+l^2)}4\right)-\frac D4\right].
$$

- $c=0$ 时先将对数项置零，再处理其余节点。合法的 $l=0$ 必有 $p=s$。对 $l>0$ 用 $\operatorname{log1p}((h-l)/l)$。
- $p<0.01s$ 时大项相消，当前实现改用 12 点 Gauss–Legendre 直接积分 $qP_2(w)/\sqrt5$。保留这个保护分支。下节给出适用于更高阶的换元。

## 5. 后续扩展，暂不加入白名单

### $\ell 0\ell$：沿用 $202$ 的换元

对偶数 $\ell>0$，$K_{\ell 0\ell}=P_\ell(u)/\sqrt{2\ell+1}$。用 Legendre 原函数或在 $[y,x]$ 上用 $\lceil(\ell+1)/2\rceil$ 点 Gauss–Legendre 精确完成内层积分。

$$
F_\ell(t)=\frac{P_{\ell+1}(t)-P_{\ell-1}(t)}{2\ell+1},\qquad
I_{\ell 0\ell}=\frac{ps}{\sqrt{2\ell+1}}[F_\ell(x)-F_\ell(y)].
$$

例如 $404$ 内层只需三点。整体验收还需验证 $L=4$ 源场。内层为多项式不保证外层也为多项式。

### $\ell\ell 0$：幂矩和稳定分支

$K_{\ell\ell0}=(-1)^\ell P_\ell(w)/\sqrt{2\ell+1}$。将 $P_\ell$ 展成幂，逐项使用

$$
M_n=\int_l^h q w^n\,dq=
\frac{1}{(2p)^n}\sum_{j=0}^n(-1)^j\binom nj c^{n-j}\Phi_{2-n+2j},
\qquad
\Phi_r=\begin{cases}(h^r-l^r)/r,&r\ne0,\\ \log(h/l),&r=0.\end{cases}
$$

$$
I_{110}=-\frac{M_1}{\sqrt3},\quad
I_{330}=-\frac{5M_3-3M_1}{2\sqrt7},\quad
I_{440}=\frac{35M_4-30M_2+3M_0}{24}.
$$

当 $c=0$ 时，直接用 $M_n=(-1)^n\Phi_{n+2}/(2p)^n$。当 $p\ll s$ 时，$p^{-n}$ 会放大抵消误差。不能将 $220$ 的阈值直接套到 $440$。建议先用下式做小半径分支，在 $0<p<s$ 时设 $\rho=p/s$、$q=s+pt$。

$$
t_-=\max(-1,(b_--s)/p),\quad t_+=\min(1,(b_+-s)/p),\qquad
w=-\frac{t+\rho(1+t^2)/2}{1+\rho t},\quad q\,dq=ps(1+\rho t)\,dt .
$$

直接在 $t$ 上积分，避免形成相消的幂矩。一次双精度测试中，$p/s$ 在 $10^{-6}$ 到 $10^{-3}$ 之间时，$440$ 直接展开的误差可达 $10^7 M_0$。另取 4000 组 $t$ 区间，$\rho$ 在 $10^{-12}$ 到 $0.1$ 间按对数均匀抽样，$\ell=1,\ldots,4$ 的 12 点与 96 点结果对 $I_{\ell\ell0}/M_0$ 的最大绝对差小于 $1.1\times10^{-15}$。后者只验证换元后的内层，未覆盖壳边界反算和外层收敛。

### $112$：把角核和测度合并

令 $v=(q^2+s^2-p^2)/(2qs)$、$d=(p-q)/s$。将 $K_{112}=(3uv-w)/\sqrt{30}$ 乘以 $pq$，可消去两条外边的分母。

$$
G=pqK_{112}=\frac{(p+q)^2(1-3d^2)+s^2(1+d^2)}{4\sqrt{30}} .
$$

固定 $s>0$，$G$ 为四次多项式。每段的 $q$ 上下界均为一次函数或常数，内层积分后关于 $p$ 至多五次。因此每段 $3\times3$ 点足够。直接积分 $G\,dp\,dq$，不要再乘 $pq$。原点响应为零，$H_{112}N_{112}=3\sqrt{30}$。

在 404 组壳对与半径的测试中，此规则与同分段的 $32\times32$ 点直接求积最大绝对差小于 $8.3\times10^{-16}$。两种方法共用分段逻辑，仍需独立检查边界、源场及端到端归一化。

## 6. 修改积分算法时的检查项目

- **几何。** 检查 $s=0$、首壳含零、两壳相接或分离、极窄壳和支撑端点。验证 $\int s^2\mathcal R_{000}^{ab}(s)\,ds=1$，以及 $202,220$ 满足 $|\mathcal R_\lambda|\le\mathcal R_{000}/\sqrt5$。参考值接近零时按单极尺度判断误差。
- **收缩。** 用常数单极源验证分母，比较完整矩阵的对角线与单独计算结果。FSR 对外壳方向做连续平均，即使径向求积精确，也不保证与笛卡尔网格 FFT 逐点相同。
- **并行。** 立方盒用整数平方半径分组。空 rank 的带权和也要显式转为 float64 后再归约。改变 MPI 布局时重建本地索引，比较首次建表和缓存命中的结果。
- **性能。** 分开统计权重构建、源场累加和矩阵乘法。原型对角测试中约 86% 的外层节点槽位无效，优先压缩空段，再考虑降低阶数。无效比例不能直接换算成加速比。

参见[响应与收缩的实现](../src/cosmonpc/s3_fsr.py)、[SN3 单元测试](../tests/test_s3.py)和 [MPI 验证说明](../tests/validation/README.md)。
