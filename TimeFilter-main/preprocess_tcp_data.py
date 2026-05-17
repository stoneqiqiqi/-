"""
TCP 数据预处理脚本 (多站对版本)
以各站对 RTT 时间戳为基准, 将多个地面站对的 TCP 指标合并为统一时间序列。

输入目录结构:
  1170to1252/
    tcp_flow_0_rtt.csv               [flow_id, timestamp_ns, rtt_ns]
    tcp_flow_0_cwnd.csv              [flow_id, timestamp_ns, cwnd_bytes]
    tcp_flow_0_rate_in_intervals.csv [flow_id, start_ns, end_ns, rate_bps]
                                     或 3 列 [flow_id, time_ns, rate_bps]
  1173to1241/  (同上)
  1174to1229/  (同上)

输出:
  data/tcp_merged.csv  date, 1170_1252_rtt, 1170_1252_cwnd, ..., 1174_1229_rate

用法: python preprocess_tcp_data.py
"""

import pandas as pd
import numpy as np
import os
import argparse

NS_TO_SEC = 1e9
NS_TO_MS  = 1e6
MSS = 1380.0

parser = argparse.ArgumentParser(description='TCP data preprocessing (multi-pair)')
parser.add_argument('--data_root', type=str, default='.',
                    help='包含 1170to1252/, 1173to1241/, 1174to1229/ 的根目录')
parser.add_argument('--pairs', type=str, nargs='+',
                    default=['1170to1252', '1173to1241', '1174to1229'],
                    help='站对目录列表')
parser.add_argument('--output_dir',  type=str, default='./data/')
parser.add_argument('--output_file', type=str, default='tcp_merged.csv')
parser.add_argument('--mss', type=float, default=1380.0)
parser.add_argument('--interp_method', type=str, default='linear',
                    help='插值方法: linear, nearest, cubic')
parser.add_argument('--grid_interval', type=str, default='2.5ms',
                    help='公共时间网格间隔 (如 2.5ms, 5ms, 10ms)')
args = parser.parse_args()

MSS = args.mss


def load_rtt_csv(file_path, pair_name):
    """读取 RTT: ns→秒, rtt_ns→ms"""
    print(f"  [{pair_name}] RTT: {file_path}")
    df = pd.read_csv(file_path, header=None, names=['flow_id', 'ts_ns', 'rtt_ns'])
    df = df[df['flow_id'] == 0].copy()
    df['timestamp'] = df['ts_ns'] / NS_TO_SEC
    df['value']     = df['rtt_ns'] / NS_TO_MS
    df = df.dropna(subset=['timestamp']).sort_values('timestamp')
    df = df.drop_duplicates('timestamp', keep='last')
    df = df.set_index('timestamp')
    print(f"     -> {len(df)} 条")
    return df[['value']].rename(columns={'value': f'{pair_name}_rtt'})


def load_cwnd_csv(file_path, pair_name):
    """读取 CWND: ns→秒, bytes→段数"""
    print(f"  [{pair_name}] CWND: {file_path}")
    df = pd.read_csv(file_path, header=None, names=['flow_id', 'ts_ns', 'cwnd_bytes'])
    df = df[df['flow_id'] == 0].copy()
    df['timestamp'] = df['ts_ns'] / NS_TO_SEC
    df['value']     = df['cwnd_bytes'] / MSS
    df = df.dropna(subset=['timestamp']).sort_values('timestamp')
    df = df.drop_duplicates('timestamp', keep='last')
    df = df.set_index('timestamp')
    print(f"     -> {len(df)} 条")
    return df[['value']].rename(columns={'value': f'{pair_name}_cwnd'})


def load_rate_csv(file_path, pair_name):
    """读取 Rate: ns→秒, 去连续重复值, 值保持原样"""
    print(f"  [{pair_name}] Rate: {file_path}")
    first_row = pd.read_csv(file_path, nrows=1, header=None)
    ncols = first_row.shape[1]
    if ncols == 4:
        names = ['flow_id', 'start_ns', 'end_ns', 'rate']
    elif ncols == 3:
        names = ['flow_id', 'time_ns', 'rate']
    else:
        raise ValueError(f"无法识别的列数: {ncols}")
    df = pd.read_csv(file_path, header=None, names=names)
    df = df[df['flow_id'] == 0].copy()
    if ncols == 4:
        df['timestamp'] = (df['start_ns'] + df['end_ns']) / 2 / NS_TO_SEC
    else:
        df['timestamp'] = df['time_ns'] / NS_TO_SEC
    df['value'] = df['rate']
    df = df.dropna(subset=['timestamp']).sort_values('timestamp')
    df = df.drop_duplicates('timestamp', keep='last')
    df = df.set_index('timestamp')
    df = df.loc[df['value'] != df['value'].shift()]
    df = df[['value']].rename(columns={'value': f'{pair_name}_rate'})
    print(f"     -> {len(df)} 条 (去重后)")
    return df


def process_pair(pair_dir):
    """处理一个站对, 返回以 RTT 锚点对齐且合并好的 DataFrame (索引为秒时间戳)"""
    pair_name = os.path.basename(pair_dir)
    print(f"\n[处理] {pair_name}")

    df_rtt  = load_rtt_csv( os.path.join(pair_dir, 'tcp_flow_0_rtt.csv'),  pair_name)
    df_cwnd = load_cwnd_csv(os.path.join(pair_dir, 'tcp_flow_0_cwnd.csv'), pair_name)
    df_rate = load_rate_csv(os.path.join(pair_dir, 'tcp_flow_0_rate_in_intervals.csv'), pair_name)

    # 以 RTT 为锚点, cwnd inner join, rate 线性插值
    anchor = df_rtt.index
    merged = df_rtt.join(df_cwnd, how='inner')

    df_rate = df_rate.reindex(df_rate.index.union(anchor))
    df_rate = df_rate.interpolate(method=args.interp_method, limit_direction='both')
    df_rate = df_rate.reindex(anchor)
    n_miss = df_rate.isna().sum().sum()
    if n_miss > 0:
        print(f"  [{pair_name}] Rate 仍有 {n_miss} 缺失, ffill/bfill 兜底")
        df_rate = df_rate.ffill().bfill()

    rate_col = f'{pair_name}_rate'
    merged[rate_col] = df_rate[rate_col]
    merged = merged.dropna()

    print(f"  [{pair_name}] 合并后: {len(merged)} 条, "
          f"时间范围 {merged.index.min():.3f}s ~ {merged.index.max():.3f}s")
    return merged


def main():
    # 1. 逐站对处理
    pair_dirs = [os.path.join(args.data_root, p) for p in args.pairs]
    dfs = []
    for d in pair_dirs:
        if not os.path.isdir(d):
            print(f"[跳过] 目录不存在: {d}")
            continue
        dfs.append(process_pair(d))

    if len(dfs) < 2:
        print("至少需要 2 个有效站对才能合并, 直接保存单个站对结果")

    # 2. 找到所有站对的时间交集
    t_min = max(df.index.min() for df in dfs)
    t_max = min(df.index.max() for df in dfs)
    print(f"\n[公共时间交集] {t_min:.3f}s ~ {t_max:.3f}s ({(t_max-t_min):.1f}s)")

    # 3. 公共时间网格 (覆盖交集区间)
    common_grid = pd.timedelta_range(
        start=pd.Timedelta(seconds=t_min),
        end=pd.Timedelta(seconds=t_max),
        freq=args.grid_interval
    ).total_seconds().values  # float 秒数组

    print(f"[公共网格] 步长={args.grid_interval}, 共 {len(common_grid)} 个时间点")

    # 4. 所有站对统一重索引 + 线性插值到公共网格
    df_merged = pd.DataFrame(index=common_grid)
    all_cols = []
    for df_pair in dfs:
        df_aligned = df_pair.reindex(df_pair.index.union(common_grid))
        df_aligned = df_aligned.interpolate(method=args.interp_method, limit_direction='both')
        df_aligned = df_aligned.reindex(common_grid)
        if df_aligned.isna().sum().sum() > 0:
            df_aligned = df_aligned.ffill().bfill()
        for col in df_aligned.columns:
            df_merged[col] = df_aligned[col].values
            all_cols.append(col)

    # 5. 输出
    BASE_DATE = pd.Timestamp('2026-04-01T00:00:00')
    df_merged = df_merged.reset_index()
    df_merged = df_merged.rename(columns={'index': 'date'})
    df_merged['date'] = (BASE_DATE + pd.to_timedelta(df_merged['date'], unit='s')).dt.strftime('%Y-%m-%d %H:%M:%S.%f')

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, args.output_file)
    df_merged.to_csv(output_path, index=False)

    n_vars = len(all_cols)
    print(f"\n[完成] {output_path}")
    print(f"  形状: {df_merged.shape[0]} 行 × {df_merged.shape[1]} 列")
    print(f"  变量 ({n_vars} 个): {all_cols}")
    print(f"  缺失值: {df_merged.isnull().sum().sum()}")
    print(f"\n[数据预览]")
    print(df_merged.head(5))


if __name__ == '__main__':
    main()
