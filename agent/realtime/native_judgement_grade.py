"""读取固定判定区域的等级和方向字形，不产生输入或按键归属凭据。"""

import hashlib
import json
from pathlib import Path
import time
from functools import lru_cache

import cv2
import numpy as np

from .vision_io import imread_unicode
from .timing_feedback import TimingFeedback

ASSETS = Path(__file__).resolve().parents[2] / 'resource/image/NativeOrdinaryProof'
ROI = (515, 475, 765, 555)
SCALES = tuple(round(.60 + .025 * i, 3) for i in range(11))
TEMPLATE_SHA256 = {
    'PERFECT': 'b5603c8838067de679e63b0728054023aee1bb1aef0696f4cd09db718443e096',
    'GREAT': 'fbaf17bfcbb2111050fec1a38448a7ef99fb67a49196d4e0cb0a193c20d2fb46',
}


def feature(image):
    value=image.astype(np.float32)
    low=value.min(axis=2)
    span=value.max(axis=2)-low
    # 复用色度，投影为P/G共同的品红字形笔画；白glow/橙SLOW不提供正笔画。
    return np.where(span>=40,np.maximum(0,np.minimum(value[:,:,0],value[:,:,2])-value[:,:,1])/np.maximum(span,1),0)


def calibration_good_visible(image) -> bool:
    """只确认归一画面固定判定位置的完整 GOOD，不提供普通判定分类。"""
    if (not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3)
            or image.dtype != np.uint8):
        return False
    hsv = cv2.cvtColor(image[482:534, 546:734], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (25, 100, 110), (83, 255, 255))
    return _good_mask_visible(mask)


def _good_mask_visible(mask, *, ignore_background=False):
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    components = sorted((label for label in range(1, count) if stats[label, 4] >= 40),
                        key=lambda label: stats[label, 0])
    if ignore_background:
        # 额外音符只可在完整字形之外；不能拼补或遮挡四个字母。
        components = [label for label in components
                      if 28 <= stats[label, 2] <= 41 and 29 <= stats[label, 3] <= 41
                      and 450 <= stats[label, 4] <= 900 and 27 <= centres[label, 1] <= 35]
    if len(components) != 4:
        return False
    glyphs = []
    # 固定中心容许文字自身的弹出缩放，不搜索画面上的绿色音符。
    for index, label in enumerate(components):
        x, y, width, height, area = stats[label]
        cx, cy = centres[label]
        if (not 28 <= width <= 41 or not 29 <= height <= 41 or not 450 <= area <= 900
                or abs(cx - (36, 73, 114, 153)[index]) > 9 or not 27 <= cy <= 35
                or not .38 <= area / (width * height) <= .72):
            return False
        glyph = (labels[y:y + height, x:x + width] == label).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(glyph, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = [contour for contour, relation in zip(contours, hierarchy[0]) if relation[3] >= 0]
        if len(holes) != (0 if index == 0 else 1):
            return False
        if holes:
            hx, hy, hw, hh = cv2.boundingRect(holes[0])
            if (not .23 <= cv2.contourArea(holes[0]) / (width * height) <= .40
                    or not .45 <= hw / width <= .72 or not .60 <= hh / height <= .88
                    or abs((hx + hw / 2) / width - .5) > .12
                    or abs((hy + hh / 2) / height - .5) > .13):
                return False
        # 分区笔画确认 G 的右上开口和右下横笔、O 的环及 D 的左竖边。
        normal = cv2.resize(glyph.astype(np.float32) / 255, (32, 32))
        grid = normal.reshape(4, 8, 4, 8).mean(axis=(1, 3))
        if index == 0:
            if (min(grid[1:3, 0]) < .75 or grid[1, 3] > .38
                    or grid[2, 3] < .75 or grid[2, 2] < .30
                    or min(grid[0, 1:3]) < .65 or grid[3, 1] < .60):
                return False
        elif index in (1, 2):
            if (min(grid[1:3, 0]) < .70 or min(grid[1:3, 3]) < .70
                    or max(grid[1:3, 1:3].flat) > .30
                    or min(grid[0, 1:3]) < .65 or min(grid[3, 1:3]) < .40
                    or max(grid[0, (0, 3)]) > .60):
                return False
        elif min(grid[:, 0]) < .75 or max(grid[1:3, 1]) > .15:
            return False
        glyphs.append(normal)
    # 两个 O 同时出现但形状互不相干，也不能当成完整文字。
    return bool(np.mean(np.abs(glyphs[1] - glyphs[2])) <= .12)


def _glyph_grid(labels, label, stats):
    x, y, width, height, _ = stats[label]
    glyph = (labels[y:y + height, x:x + width] == label).astype(np.float32)
    normal = cv2.resize(glyph, (16, 16))
    return normal.reshape(4, 4, 4, 4).mean(axis=(1, 3))


def _fast_grids_visible(grids, *, stem=.25):
    f, a, s, t = grids
    return bool(min(f[:, 0]) >= .65 and min(f[0, 1:]) >= .50 and max(f[3, 2:]) <= .25
                and min(a[3, (0, 3)]) >= .40 and max(a[0, (0, 3)]) <= .30
                and s[1, 0] >= .35 and s[2, 3] >= .40
                and min(t[0, 1:3]) >= .60 and max(t[1:, (0, 3)].flat) <= .25
                and min(t[1:, 1:3].flat) >= stem)


def _rapid_fast_letters_visible(hsv, blue):
    # 音符可连接条边，旧证据 ROI 也可能裁掉下边；只容忍外边受损，四字仍须完整。
    white = cv2.inRange(hsv[7:35, 47:120], (0, 0, 150), (179, 110, 255))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(white)
    glyphs = sorted((i for i in range(1, count)
                     if 6 <= stats[i, 2] <= 18 and 10 <= stats[i, 3] <= 21
                     and stats[i, 4] >= 20), key=lambda i: stats[i, 0])
    if len(glyphs) != 4:
        return False
    left = stats[glyphs[0], 0] + 47
    right = stats[glyphs[-1], 0] + stats[glyphs[-1], 2] + 47
    top = min(stats[i, 1] for i in glyphs) + 7
    bottom = max(stats[i, 1] + stats[i, 3] for i in glyphs) + 7
    if (not 40 <= right - left <= 64 or abs((left + right) / 2 - 84) > 5
            or not 12 <= (top + bottom) / 2 <= 28
            or max(stats[i, 1] for i in glyphs) - min(stats[i, 1] for i in glyphs) > 3
            or max(stats[i, 3] for i in glyphs) > min(stats[i, 3] for i in glyphs) * 1.3
            or any(not .25 <= stats[i, 4] / (stats[i, 2] * stats[i, 3]) <= .85 for i in glyphs)):
        return False
    if not _fast_grids_visible([_glyph_grid(labels, i, stats) for i in glyphs], stem=.20):
        return False
    # 字的两侧和字间必须仍有连续蓝底；纯白文字、散落蓝音符不提供方向证据。
    if (np.mean(blue[top:bottom, left - 20:left - 4] > 0) < .60
            or np.mean(blue[top:bottom, right + 4:right + 20] > 0) < .60
            or np.mean(blue[top:bottom, left - 20:right + 20] > 0) < .58):
        return False
    return True


def rapid_timing_direction_visible(image, kind: TimingFeedback) -> bool:
    """完整方向条的轻量形状门禁；不计票、不推断独立判定。"""
    if (not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3)
            or image.dtype != np.uint8 or not isinstance(kind, TimingFeedback)):
        return False
    hsv = cv2.cvtColor(image[522:562, 558:722], cv2.COLOR_BGR2HSV)
    bounds = ((95, 110, 100), (120, 255, 255)) if kind is TimingFeedback.FAST else (
        (0, 140, 100), (25, 255, 255))
    mask = cv2.inRange(hsv, *bounds)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if (not 98 <= width <= 148 or not 15 <= height <= 25
                or abs(x + width / 2 - 84) > 5
                or not 12 <= y + height / 2 <= 27
                or not .67 <= area / (width * height) <= .90):
            continue
        # 蓝/橙音符也有宽横边；必须同时出现条内完整四字和两端留白。
        inner = hsv[y + 2:y + height - 2, x + 8:x + width - 8]
        white = cv2.inRange(inner, (0, 0, 150), (179, 110, 255))
        total, glyph_labels, glyph_stats, _ = cv2.connectedComponentsWithStats(white)
        glyphs = sorted((i for i in range(1, total) if glyph_stats[i, 4] >= 15),
                        key=lambda i: glyph_stats[i, 0])
        if len(glyphs) != 4:
            continue
        if any(not .055 <= glyph_stats[i, 2] / width <= .15
               or glyph_stats[i, 3] < height * .60
               or not .25 <= glyph_stats[i, 4] / (glyph_stats[i, 2] * glyph_stats[i, 3]) <= .85
               for i in glyphs):
            continue
        left = glyph_stats[glyphs[0], 0] + 8
        right = glyph_stats[glyphs[-1], 0] + glyph_stats[glyphs[-1], 2] + 8
        if not .24 <= left / width <= .36 or not .64 <= right / width <= .78:
            continue
        grids = [_glyph_grid(glyph_labels, i, glyph_stats) for i in glyphs]
        if kind is TimingFeedback.FAST:
            if not _fast_grids_visible(grids):
                continue
        else:
            s, l, o, w = grids
            if (s[1, 0] < .30 or s[2, 3] < .30 or min(l[:, 0]) < .55
                    or max(l[:3, 2:].flat) > .30 or min(l[3, 1:3]) < .50
                    or min(o[1:3, (0, 3)].flat) < .45
                    or max(o[1:3, 1:3].flat) > .35
                    or min(w[0, (0, 3)]) < .30):
                continue
        return True
    return bool(kind is TimingFeedback.FAST and np.count_nonzero(mask) >= 600
                and _rapid_fast_letters_visible(hsv, mask))


@lru_cache(maxsize=1)
def _rapid_great_reference():
    path = ASSETS / 'judge_great.png'
    if hashlib.sha256(path.read_bytes()).hexdigest() != TEMPLATE_SHA256['GREAT']:
        raise ValueError('ordinary-grade-sha-mismatch')
    sprite = imread_unicode(path, cv2.IMREAD_UNCHANGED)
    mask = ((feature(sprite[:, :, :3]) > .45) & (sprite[:, :, 3] >= 160)).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    return cv2.resize(mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32), (128, 32))


def _rapid_bad_visible(hsv):
    mask = cv2.inRange(hsv, (90, 120, 100), (130, 255, 255))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    glyphs = sorted((i for i in range(1, count)
                     if 24 <= stats[i, 2] <= 45 and 28 <= stats[i, 3] <= 42
                     and stats[i, 4] >= 300 and 25 <= centres[i, 1] <= 36),
                    key=lambda i: stats[i, 0])
    if len(glyphs) != 3:
        return False
    for index, label in enumerate(glyphs):
        # D 的左竖使笔画像素质心偏左，按字形质心定位而非等分三个外框。
        if abs(centres[label, 0] - (55, 94, 126)[index]) > 10:
            return False
        x, y, width, height, area = stats[label]
        if not .30 <= area / (width * height) <= .80:
            return False
        glyph = (labels[y:y + height, x:x + width] == label).astype(np.uint8)
        contours, hierarchy = cv2.findContours(glyph, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = [c for c, relation in zip(contours, hierarchy[0]) if relation[3] >= 0
                 and cv2.contourArea(c) > width * height * .035]
        if len(holes) != (2, 1, 1)[index]:
            return False
        grid = _glyph_grid(labels, label, stats)
        if index in (0, 2):
            if min(grid[:, 0]) < .65 or max(grid[1:3, 1]) > (.80 if index == 0 else .45):
                return False
        elif (min(grid[3, (0, 3)]) < .40 or max(grid[0, (0, 3)]) > .30
              or min(grid[2, 1:3]) < .35):
            return False
    return True


def prepare_rapid_grade():
    """在创建观察器时缓存模板，演奏中的首次命中也不读盘。"""
    _rapid_great_reference()


def rapid_judgement_grade(image, kind: TimingFeedback, *, allow_direction_only=False) -> str | None:
    """固定小 ROI 识别完整 GOOD/BAD/GREAT 与方向条，不产生方向归属或时间凭据。"""
    if not rapid_timing_direction_visible(image, kind):
        return None
    return _rapid_text(image) or ('direction-only' if allow_direction_only else None)


def _rapid_text(image):
    hsv = cv2.cvtColor(image[482:534, 546:734], cv2.COLOR_BGR2HSV)
    if _good_mask_visible(cv2.inRange(hsv, (25, 100, 110), (83, 255, 255)), ignore_background=True):
        return 'GOOD'
    if _rapid_bad_visible(hsv):
        return 'BAD'
    mask = cv2.inRange(hsv, (140, 100, 100), (179, 255, 255))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    glyphs = sorted((i for i in range(1, count) if 16 <= stats[i, 2] <= 38
                     and 25 <= stats[i, 3] <= 41 and stats[i, 4] >= 200
                     and 25 <= centres[i, 1] <= 36), key=lambda i: stats[i, 0])
    if len(glyphs) != 5:
        return None
    x = min(stats[i, 0] for i in glyphs)
    y = min(stats[i, 1] for i in glyphs)
    right = max(stats[i, 0] + stats[i, 2] for i in glyphs)
    bottom = max(stats[i, 1] + stats[i, 3] for i in glyphs)
    if abs((x + right) / 2 - 94) > 5 or not 120 <= right - x <= 170:
        return None
    selected = np.isin(labels[y:bottom, x:right], glyphs).astype(np.float32)
    normal = cv2.resize(selected, (128, 32))
    try:
        reference = _rapid_great_reference()
    except (OSError, ValueError):
        # 缺失或失配的附加字形资源不能中断演奏，也不能降为颜色命中。
        return None
    # 只按观测到的完整五字边界归一一次，不在整帧或多尺度上搜索。
    overlap = np.minimum(normal, reference).sum() / np.maximum(normal, reference).sum()
    return 'GREAT' if overlap >= .68 else None


class OrdinaryVisualExtractor:
    def __init__(self, asset_root=None):
        self.templates={}
        root=ASSETS if asset_root is None else Path(asset_root)
        metadata=json.loads((root/'source-and-rects.json').read_text(encoding='utf-8'))
        if metadata.get('bundle_sha256') != 'eaa5bb5aa21e2caefa31ec76476cb825b14617b81f3176cc56467c46a377b475':
            raise ValueError('ordinary-grade-source-mismatch')
        for name in ('PERFECT','GREAT'):
            entry=next(row for row in metadata['sprites'] if row['name']=='judge_'+name.lower())
            path=root/(entry['name']+'.png')
            if (entry['png_sha256'] != TEMPLATE_SHA256[name]
                    or hashlib.sha256(path.read_bytes()).hexdigest() != TEMPLATE_SHA256[name]):
                raise ValueError('ordinary-grade-sha-mismatch')
            image=imread_unicode(path,cv2.IMREAD_UNCHANGED)
            count,labels,stats,_=cv2.connectedComponentsWithStats((image[:,:,3]>=160).astype(np.uint8))
            keep=np.zeros(image.shape[:2],np.uint8)
            for label in range(1,count):
                if stats[label,cv2.CC_STAT_AREA]>=30:keep[labels==label]=255
            contours,_=cv2.findContours(keep,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            support=np.zeros_like(keep)
            cv2.drawContours(support,contours,-1,255,cv2.FILLED)
            support=cv2.dilate(support,np.ones((3,3),np.uint8))
            ink=feature(image[:,:,:3]);ink[support==0]=0
            full_strokes=((image[:,:,:3].max(axis=2).astype(np.int16)-image[:,:,:3].min(axis=2))>=40).astype(np.float32)
            full_strokes[support==0]=0
            self.templates[name]=[]
            for scale in SCALES:
                template=cv2.resize(ink,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
                mask=cv2.resize(support,(template.shape[1],template.shape[0]),interpolation=cv2.INTER_NEAREST)
                strokes=cv2.resize(full_strokes,(template.shape[1],template.shape[0]),interpolation=cv2.INTER_LINEAR)
                self.templates[name].append((scale,template,mask,strokes))

    def scores(self,image):
        started=time.perf_counter()
        if image is None or image.shape!=(720,1280,3):return dict(reason='resolution',category='unknown')
        roi=feature(image[475:555,515:765])
        original_roi=image[475:555,515:765]
        all_ink=(original_roi.max(axis=2).astype(np.int16)-original_roi.min(axis=2))>=40
        output=[]
        for name,variants in self.templates.items():
            best=dict(name=name,score=-1.)
            for scale,template,mask,strokes in variants:
                h,w=template.shape
                # 只在原固定显示中心(640,514)±3px搜索，不把全ROI或动画外形任意拖来匹配。
                x=int(round(640-w/2))-515;y=int(round(514-h/2))-475
                patch=roi[y-3:y+h+3,x-3:x+w+3]
                if patch.shape!=(h+6,w+6):continue
                values=cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)
                _,score,_,pos=cv2.minMaxLoc(values)
                if score>best['score']:
                    px=x-3+pos[0];py=y-3+pos[1]
                    target=all_ink[py:py+h,px:px+w]
                    # 独有品红笔画按归一字宽分三区。缺字/只露首字不能只凭一个局部高分通过。
                    coverage=[]
                    for region in np.array_split(np.arange(w),3):
                        positive=(strokes[:,region]>.50)&(mask[:,region]>0)
                        coverage.append(float(target[:,region][positive].mean()) if positive.any() else None)
                    best=dict(name=name,score=float(score),scale=scale,bbox=[px+515,py+475,px+w+515,py+h+475],
                              stroke_coverage=coverage)
            output.append(best)
        output.sort(key=lambda row:row['score'],reverse=True)
        margin=output[0]['score']-output[1]['score']
        coverage=output[0].get('stroke_coverage',[])
        accepted=(output[0]['score']>=.60 and margin>=.25 and len(coverage)==3
                  and all(value is not None and value>=.70 for value in coverage))
        return dict(candidate=output[0]['name'],category=output[0]['name'] if accepted else 'unknown',
                    scores=output,margin=margin,reason='glyph-candidate' if accepted else 'score-margin-or-missing-strokes',
                    elapsed_ms=(time.perf_counter()-started)*1000)
