import matplotlib.pyplot as plt
from datetime import datetime
import calendar

data = {
    "20260501": {"count": 115405, "scene": "all"},
    "20260505": {"count": 2779, "scene": "dazu_half"},
    "20260605": {"count": 9052, "scene": "dazu_0416"},
    "20260618": {"count": 8457, "scene": "jialing_loop1"},
    "20260629": {"count": 2017, "scene": "jialing_road"},
    "20260630": {"count": 4482, "scene": "jialing_loop2"},
}

# 按时间排序日期
sorted_date_keys = sorted(data.keys(), key=lambda x: datetime.strptime(x, "%Y%m%d"))

# 按周分组统计
weekly_data = {}
for date_key in sorted_date_keys:
    date_obj = datetime.strptime(date_key, "%Y%m%d")
    # 获取年份和周数（ISO周数）
    year, week_num, _ = date_obj.isocalendar()
    week_num -= 1  # ISO周数从1开始，这里转换为0开始
    week_key = f"Week_{week_num}"
    
    if week_key not in weekly_data:
        weekly_data[week_key] = {
            "total": 0,
            "dates": []
        }
    weekly_data[week_key]["total"] += data[date_key]["count"]
    weekly_data[week_key]["dates"].append(date_obj)

# 按周排序
ordered_weeks = sorted(weekly_data.keys(), key=lambda x: int(x.replace("Week_", "")))
weekly_totals = [weekly_data[week]["total"] for week in ordered_weeks]

# 计算累计 & 前序基底高度
cum_total = []
base_list = []  # 第一周基底为0
current_sum = 0
for total in weekly_totals:
    prev_sum = current_sum
    current_sum += total
    cum_total.append(current_sum)
    base_list.append(prev_sum)


# 绘图
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(12, 6))

# 底层：之前累计总量
bar_base = ax.bar(ordered_weeks, base_list, color="#a0c4ff", label="Accumulated")
# 上层：当周新增增量
bar_inc = ax.bar(ordered_weeks, weekly_totals, bottom=base_list, color="#f56666", label="New Increment")

ax.set_xlabel("Week", fontsize=12)
ax.set_ylabel("Data Volume", fontsize=12)
ax.set_title("Cumulative Data Volume (Weekly)", fontsize=14)
ax.legend(loc="upper left")
plt.xticks(rotation=0)

# 在红色增量部分中间显示当周增量
for i, inc in enumerate(weekly_totals):
    ax.text(i, base_list[i] + inc / 2, f'+{inc:,}', ha='center', va='center', fontsize=9, color="#10E537", fontweight='bold')

# 在每个条形图顶部显示累计总量
for i, total in enumerate(cum_total):
    ax.text(i, total, f'{total:,}', ha='center', va='bottom', fontsize=10, color="#323232", fontweight='bold')

plt.tight_layout()

plt.savefig("data_trend.png", dpi=300)
plt.show()