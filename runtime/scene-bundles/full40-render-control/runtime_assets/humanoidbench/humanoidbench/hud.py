"""Chinese shortcut panel composited inside the MuJoCo viewport."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')

@lru_cache(maxsize=16)
def panel(width, selected, mode, paused, expanded):
    font_path = FONT if FONT.exists() else 'DejaVuSans.ttf'
    size = max(12, min(20, width // 24))
    normal = ImageFont.truetype(str(font_path), size)
    small = ImageFont.truetype(str(font_path), max(11, size-3))
    rows = [
        ('F6', '进入 / 退出布局编辑'),
        ('T', '切换门柜 / 可移动物体'),
        ('[  /  ]', '选择上一个 / 下一个'),
        ('F', '聚焦选中物体'),
        ('O  /  P', '打开 / 关闭门柜'),
        ('-  /  =', '减小 / 增大开合量'),
        ('J  /  L', 'X 轴移动 − / + 2 cm'),
        ('K  /  I', 'Y 轴移动 − / + 2 cm'),
        ('N  /  U', '向下 / 向上移动 2 cm'),
        ('Q  /  E', '旋转 + / − 5°'),
        ('B', '撤销姿态修改'),
        ('F5  /  F9', '保存 / 恢复状态'),
        ('空格 / R', '运行暂停 / 重置场景'),
        ('1  /  2', '俯视 / 总览'),
        ('W  /  C', '墙体 / 碰撞体显示'),
        ('H', '收起 / 展开此面板'),
    ] if expanded else [('H', '展开快捷键面板')]
    if mode.startswith('layout/') and expanded:
        rows = [('TAB', '范围：'+('当前任务' if mode.endswith('task') else '整个场景')),('[ / ]','选择家具或物体'),('F','聚焦选中对象'),('J/L K/I','X / Y 平移 2 cm'),('N / U','向下 / 向上 2 cm'),('Q / E','旋转 ±5°'),('Delete','删除选中对象'),('B','撤销上一步'),('R','丢弃本次编辑'),('F8','保存到 Blender 并导出'),('F10','导出完成后重载'),('F6','退出布局编辑'),('1 / 2','俯视 / 总览')]
    line = size + 10
    height = 120 + len(rows)*line
    image = Image.new('RGB', (width, height), '#172537')
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((1,1,width-2,height-2), radius=10, outline='#69829c', width=2)
    draw.text((14,10), '交互操作  ·  '+('已暂停' if paused else '运行中'), font=normal, fill='#ffffff')
    draw.text((14,40), ('布局编辑' if mode.startswith('layout/') else '门柜' if mode == 'doors' else '可移动物体')+'  |  橙色标记为选中对象', font=small, fill='#a9cbe8')
    # Trim long object names to panel width instead of clipping the panel.
    label = selected
    while draw.textlength(label, font=small) > width-30 and len(label)>3:
        label = label[:-4]+'...'
    draw.text((14,62), label, font=small, fill='#ffd48a')
    for i,(key,desc) in enumerate(rows):
        y = 88+i*line
        draw.text((14,y), key, font=normal, fill='#8dd6ff')
        draw.text((width//3,y), desc, font=normal, fill='#f0f4f8')
    draw.text((14,height-25), '姿态编辑自动暂停；不是机器人控制策略。', font=small, fill='#c4ccd7')
    return np.asarray(image).copy()
