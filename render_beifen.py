import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager as fm
from matplotlib.ticker import ScalarFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ===================== 鐢ㄦ埛閰嶇疆鍖哄煙 =====================
ALGORITHMS = {
    r"DeepSeek-R1": "D:\\Project\\Fog_beifen\\sac_lr_3e3/logs",
    r"GPT-4": "D:\\Project\\Fog_beifen\\Proposed/logs",
    r"Qwen-3": "D:\\Project\\Fog_beifen\\sac_lr_3e5/logs",
    r"GLM-4.6": "D:\\Project\\Fog_beifen\\sac_lr_3e6/logs",
}

TAG_NAME = "env/rewards"
SMOOTH_WEIGHT = 0.6
OUTPUT_FILENAME = "comparison_result.png"
"""
"Proposed": "D:\\Project\\Fog_beifen\\Proposed/logs",
"FMP": "D:\\Project\\Fog_beifen\\max_power/logs",
"RMAS": "D:\\Project\\Fog_beifen\\random_sac/logs",
"PDDPG": "D:\\Project\\Fog_beifen\\ddpg/logs",
"ETES": "D:\\Project\\Fog_beifen\\all_sac/logs",
"RAPS": "D:\\Project\\Fog_beifen\\no_matching/logs",
"GM": "D:\\Project\\Fog_beifen\\greedy/logs",
"""

# =======================================================
def smooth(scalars, weight):
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return np.array(smoothed)


def read_data_from_dir(log_dir, tag):
    files = glob.glob(os.path.join(log_dir, "**", "events.out.tfevents*"), recursive=True)
    all_runs_data = []
    for f in files:
        try:
            ea = EventAccumulator(f, size_guidance={'scalars': 0})
            ea.Reload()
            if tag in ea.Tags()['scalars']:
                events = ea.Scalars(tag)
                df = pd.DataFrame({'step': [e.step for e in events], 'value': [e.value for e in events]})
                all_runs_data.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")
    return all_runs_data


def process_and_align_data(data_list):
    if not data_list: return None, None, None
    min_step = min([df['step'].min() for df in data_list])
    max_step = max([df['step'].max() for df in data_list])
    common_steps = np.linspace(min_step, max_step, 1000)
    interpolated_values = []
    for df in data_list:
        values = smooth(df['value'].values, SMOOTH_WEIGHT) if SMOOTH_WEIGHT > 0 else df['value'].values
        interpolated_values.append(np.interp(common_steps, df['step'].values, values))
    return common_steps, np.mean(interpolated_values, axis=0), np.std(interpolated_values, axis=0)


def pick_cjk_font():
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
    ]
    available = {font.name for font in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return None


def plot_main():
    # 寮哄埗鍏ㄥ眬瀛椾綋涓?Times New Roman
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.unicode_minus'] = False

    cjk_font = pick_cjk_font()
    label_kwargs = {'fontsize': 16, 'fontweight': 'bold'}
    if cjk_font:
        label_kwargs['fontname'] = cjk_font
        print(f'Using CJK font for axis labels: {cjk_font}')
    else:
        print('Warning: no CJK font found. Install Microsoft YaHei/SimHei/Noto Sans CJK SC.')

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['grid.color'] = '#F0F0F0'

    fig, ax = plt.subplots(figsize=(11, 8))

    line_styles = ['-', '--', '-.', ':', '-', '--', '-.']
    markers = ['o', 's', '^', 'D', 'v', 'p', '*']

    cmap = mpl.colormaps['Set1']
    colors = cmap(np.linspace(0, 1, len(ALGORITHMS)))

    print("=== 寮€濮嬪鐞嗘暟鎹?===")

    for idx, (label_name, dir_path) in enumerate(ALGORITHMS.items()):
        data_list = read_data_from_dir(dir_path, TAG_NAME)
        if not data_list:
            print(f"璀﹀憡: 璺緞涓嬫湭鎵惧埌鏁版嵁: {dir_path}")
            continue

        x, mean, std = process_and_align_data(data_list)
        color = colors[idx]
        m = markers[idx % len(markers)]

        # 1. 缁樺埗涓荤嚎鏉?
        ax.plot(x, mean, color=color, label=label_name, linewidth=2.5,
                linestyle=line_styles[idx % len(line_styles)],
                marker=m, markevery=80, markersize=8,
                markerfacecolor='white', markeredgewidth=1.5)

        # 2. 缁樺埗绾挎潯缁撳熬鍥炬爣 (鏂板鐐?
        ax.plot(x[-1], mean[-1], color=color, marker=m,
                markersize=8,
                markerfacecolor='white',
                markeredgewidth=1.5)

        # 鏍囧噯宸～鍏?
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.1)

    # 鏍囩
    ax.set_xlabel("\u8bad\u7ec3\u5468\u671f", **label_kwargs)
    ax.set_ylabel("\u8bad\u7ec3\u6548\u679c", **label_kwargs)

    # 绾佃酱鑼冨洿
    ax.set_ylim(-0.4, -0.15)

    # 妯潗鏍囩瀛﹁鏁版硶
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    ax.xaxis.set_major_formatter(formatter)
    ax.xaxis.get_offset_text().set_fontsize(14)

    # 鍥句緥璁剧疆 (鏀惧ぇ鍥句緥骞舵斁鍦ㄥ彸涓嬭)
    ax.legend(loc='lower right',
              ncol=1,
              frameon=True,
              edgecolor='black',
              fancybox=False,
              shadow=False,
              fontsize=18,  # 鏀惧ぇ瀛楀彿
              borderpad=1.0,  # 澧炲姞鍐呰竟璺?
              labelspacing=0.8)

    ax.grid(True, which='major', linestyle='-', alpha=0.4)
    plt.tight_layout()

    plt.savefig(OUTPUT_FILENAME, dpi=300)
    print(f"\n=== 鍥剧墖宸蹭繚瀛樹负 {OUTPUT_FILENAME} ===")
    plt.show()


if __name__ == "__main__":
    plot_main()


