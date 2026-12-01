import os
import re

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from .chat import normalize_title
from .models import ChatImage, MessageLine

_SCALED = {}
_SYSTEM_TEXT = re.compile(
    r"^(?:(?:今天|昨天|前天|星期[一二三四五六日天])?\s*\d{1,2}:\d{2}"
    r"|(?:\d{2,4}年)?\d{1,2}月\d{1,2}日(?:\s*\d{1,2}:\d{2})?"
    r"|以下为新消息|查看更多消息|以上是历史消息)$"
)
_FILE_NAME_TEXT = re.compile(r"\.[A-Za-z0-9]{1,8}(?:$|\s)", re.IGNORECASE)
_SIZE_TEXT = re.compile(
    r"\d+(?:\.\d+)?\s*(?:KB|K|MB|M|GB|G|B|字节)(?=$|\s|[，。；！？、）】》])",
    re.IGNORECASE,
)
_VIDEO_TEXT = re.compile(r"(?:\[|【)?\s*视频\s*(?:\]|】)?|video", re.IGNORECASE)


def _region(crop):
    crop = crop.astype(np.uint8)
    scale = 2 if crop.shape[0] <= 60 else 1
    if scale != 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if float(gray.mean()) < 125:
        gray = 255 - gray
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _texts_scaled(reader, crop, scales=(3, 2)):
    """优先放大 3 倍识别；内存不足（bad allocation）时退回 2 倍。"""
    for scale in scales:
        try:
            enlarged = cv2.resize(crop, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
            result, _ = reader(_region(enlarged), use_cls=False)
            return result
        except Exception:
            continue
    return None


def _bounds(box):
    try:
        points = [point for point in box if point is not None and len(point) >= 2]
        if len(points) < 2:
            return None
        return (min(float(point[0]) for point in points),
                min(float(point[1]) for point in points),
                max(float(point[0]) for point in points),
                max(float(point[1]) for point in points))
    except (TypeError, ValueError, IndexError):
        return None


def _dominant_region_color(crop, bounds):
    left, top, right, bottom = (int(value) for value in bounds)
    height = bottom - top
    pad_x = max(4, int(height * 0.45))
    pad_y = max(3, int(height * 0.40))
    left = max(0, left - pad_x)
    right = min(crop.shape[1], right + pad_x)
    top = max(0, top - pad_y)
    bottom = min(crop.shape[0], bottom + pad_y)
    if right <= left or bottom <= top:
        return None, 0.0
    region = crop[top:bottom, left:right]
    sample = region[::2, ::2].reshape(-1, 3)
    if sample.size == 0:
        return None, 0.0
    quantized = (sample // 16) * 16
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    index = int(counts.argmax())
    return tuple(int(value) for value in colors[index]), float(counts[index]) / len(sample)


def _message_kind(crop, bounds, width):
    # 微信我方气泡为绿色；长回复会靠左展开，仅按文本左边界会把本方消息误判为对方。
    color, ratio = _dominant_region_color(crop, bounds)
    if color is not None and ratio >= 0.35:
        red, green, blue = color
        if green - max(red, blue) >= 24:
            return "out"
    return "in" if bounds[0] < width * 0.45 else "out"


def _page_background_gray(crop):
    sample = cv2.cvtColor(crop[::8, ::8], cv2.COLOR_RGB2GRAY)
    values, counts = np.unique(sample, return_counts=True)
    return float(values[counts.argmax()])


def _is_gray_sender_text(crop, bounds):
    left, top, right, bottom = (int(value) for value in bounds)
    left, top = max(0, left), max(0, top)
    right = min(crop.shape[1], right)
    bottom = min(crop.shape[0], bottom)
    if right <= left or bottom <= top:
        return False
    gray = cv2.cvtColor(crop[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    if float(gray.mean()) > 125:
        ink = gray[gray < 215]
        # 浅色主题里昵称是灰色，但中文黑字抗锯齿后的平均灰度也常超过 70；
        # 阈值过低会把真实群消息误当成昵称丢掉，只留下图片。
        return ink.size >= 3 and 140 <= float(ink.mean()) <= 210
    else:
        # 深色主题：昵称直接写在页面底色上，消息文字则被一圈略亮的
        # 气泡底色包住（微信里只差十几级灰）；先看外圈是否比页面亮。
        page = _page_background_gray(crop)
        # 只采样文字上方的一条带：昵称上方是深色页面，气泡文字上方仍是
        # 气泡底色。采样框下方会碰到气泡，导致昵称被误判成气泡文字。
        pad = 3
        ring_top = max(0, top - pad)
        if top - ring_top >= 1:
            ring = cv2.cvtColor(
                crop[ring_top:top, left:right], cv2.COLOR_RGB2GRAY,
            )
            if ring.size and float(np.median(ring)) - page > 12:
                return False
        ink = gray[gray > 55]
        return ink.size >= 3 and 70 <= float(ink.mean()) <= 210


def _find_group_sender(crop, first_bubble, candidates, median_height, used):
    top, left = first_bubble[2], first_bubble[1]
    bubble_width = first_bubble[3] - first_bubble[1]
    choices = []
    for index, candidate in enumerate(candidates):
        if index in used or candidate[4] > top + 2:
            continue
        gap = top - candidate[4]
        if gap < 1 or gap > max(30, median_height * 2.0):
            continue
        if (candidate[1] < left - max(24, bubble_width * 0.35)
                or candidate[1] > left + max(30, bubble_width * 0.45)):
            continue
        if candidate[3] < left - max(12, bubble_width * 0.10):
            continue
        if candidate[4] - candidate[2] > median_height * 1.6:
            continue
        gray = _is_gray_sender_text(crop, candidate[1:5])
        choices.append((
            (0 if gray else 1, gap, abs(candidate[1] - left)), index, candidate,
        ))
    if not choices:
        return None
    _, index, candidate = min(choices, key=lambda item: item[0])
    used.add(index)
    return candidate


def _texts(reader, crop):
    result, _ = reader(_region(crop), use_cls=False)
    texts = []
    for box, text, score in result or []:
        bounds = _bounds(box)
        if bounds and text.strip() and score >= 0.45:
            texts.append((bounds[1], text.strip(), bounds[3]))
    return texts


def _by_line(crops, padding=0):
    lines = []
    for y, text, bottom in sorted(crops, key=lambda item: (item[0], item[2])):
        if lines and abs(lines[-1][0] - y) <= padding:
            lines[-1][1].append(text)
        else:
            lines.append([y, [text]])
    return lines


def _text_boxes(reader, crop):
    crop = crop.astype(np.uint8)
    scale = 2 if crop.shape[0] <= 60 else 1
    if scale != 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)
    # 选中行同时包含绿色高亮和深色列表背景，全局反色阈值会吞掉文字。
    prepared = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    result, _ = reader(prepared, use_cls=False)
    boxes = []
    for box, text, score in result or []:
        bounds = _bounds(box)
        if bounds and text.strip() and score >= 0.45:
            left, top, right, bottom = bounds
            boxes.append((left, top, right, bottom, text.strip()))
    return boxes


def _box_lines(boxes, padding=0):
    lines = []
    for item in sorted(boxes, key=lambda value: (value[1], value[0])):
        if lines and abs(lines[-1][0][1] - item[1]) <= padding:
            lines[-1].append(item)
        else:
            lines.append([item])
    return [sorted(line, key=lambda value: value[0]) for line in lines]


def _box_clusters(line):
    clusters = []
    for item in line:
        gap = item[0] - clusters[-1][-1][2] if clusters else 0
        maximum_gap = max(20.0, (item[3] - item[1]) * 1.5)
        if not clusters or gap > maximum_gap:
            clusters.append([item])
        else:
            clusters[-1].append(item)
    return clusters


def _join_cluster(cluster):
    parts = []
    previous = None
    for left, top, right, bottom, text in sorted(cluster, key=lambda item: item[0]):
        if previous is not None:
            previous_left, previous_top, previous_right, previous_bottom, previous_text = previous
            gap = left - previous_right
            height = max(1.0, min(bottom - top, previous_bottom - previous_top))
            if (gap > max(2.0, height * 0.25)
                    and re.search(r"[A-Za-z0-9]$", previous_text)
                    and re.match(r"[A-Za-z0-9]", text)):
                parts.append(" ")
        parts.append(text)
        previous = (left, top, right, bottom, text)
    return "".join(parts)


def _encode_image(crop, media_type="image"):
    height, width = crop.shape[:2]
    maximum_side = 768 if media_type == "video" else 1024
    quality = 72 if media_type == "video" else 85
    scale = min(1.0, maximum_side / max(height, width))
    if scale < 1.0:
        crop = cv2.resize(crop, (int(width * scale), int(height * scale)),
                          interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not ok:
        raise RuntimeError("聊天图片编码失败")
    return buffer.tobytes()


class WeChatOCR:
    def __init__(self, model_dir=None):
        if model_dir and os.path.isdir(model_dir):
            key = os.path.abspath(model_dir).lower()
            if key not in _SCALED:
                _SCALED[key] = RapidOCR(
                    det_model_path=os.path.join(model_dir, "ch_PP-OCRv3_det_infer.onnx"),
                    rec_model_path=os.path.join(model_dir, "ch_PP-OCRv3_rec_infer.onnx"),
                    cls_model_path=os.path.join(model_dir, "ch_ppocr_mobile_v2.0_cls_infer.onnx"),
                    intra_op_num_threads=1, inter_op_num_threads=1,
                )
            self.reader = _SCALED[key]
        else:
            self.reader = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)

    def title(self, frame, area):
        pane_top = getattr(area, "y_pane", 0)
        if not isinstance(pane_top, int):
            pane_top = 0
        pane_top = max(0, min(frame.shape[0] - 1, pane_top))
        y_in = getattr(area, "y_in", frame.shape[0])
        if not isinstance(y_in, int):
            y_in = frame.shape[0]
        header_height = max(80, int((y_in - pane_top) * 0.12))
        bottom = max(
            pane_top + 1,
            min(int(area.y_top), pane_top + header_height, frame.shape[0]),
        )
        crop = frame[pane_top:bottom, area.x0:area.x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        scale = 3 if crop.shape[0] <= 240 else 2
        enlarged = cv2.resize(gray, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)
        result, _ = self.reader(enlarged, use_cls=False)
        detected = []
        for box, text, score in result or []:
            bounds = _bounds(box)
            if not bounds or not text.strip() or score < 0.45:
                continue
            left, top, right, lower = (value / scale for value in bounds)
            if not (0 <= left < right <= crop.shape[1]
                    and 0 <= top < lower <= crop.shape[0]):
                continue
            detected.append((top, text.strip(), lower, left, right))
        lines = []
        for item in sorted(detected, key=lambda value: (value[0], value[3])):
            if lines and abs(lines[-1][0][0] - item[0]) <= 8:
                lines[-1].append(item)
            else:
                lines.append([item])
        choices = []
        for line in lines:
            clusters = []
            for item in sorted(line, key=lambda value: value[3]):
                gap = item[3] - clusters[-1][-1][4] if clusters else 0
                maximum_gap = max(20.0, (item[2] - item[0]) * 1.5)
                if not clusters or gap > maximum_gap:
                    clusters.append([item])
                else:
                    clusters[-1].append(item)
            for cluster in clusters:
                text = _join_cluster([
                    (item[3], item[0], item[4], item[2], item[1])
                    for item in cluster
                ])
                if not normalize_title(text):
                    continue
                left = min(item[3] for item in cluster)
                right = max(item[4] for item in cluster)
                top = min(item[0] for item in cluster)
                choices.append((left, right, text, top))
        if not choices:
            return ""
        # 微信标题通常靠聊天区左侧；右侧可能同时存在图标文字，不能按整行拼接。
        left_choices = [item for item in choices if item[0] <= crop.shape[1] * 0.30]
        if left_choices:
            # 标题从左侧开始；只合并紧邻标题的片段，避免把右侧较宽的图标文字选为标题。
            leftmost = min(item[0] for item in left_choices)
            title_zone = max(24.0, crop.shape[0] * 0.12)
            left_choices = [item for item in left_choices
                            if item[0] - leftmost <= title_zone]
            choices = left_choices
        return min(choices, key=lambda item: (item[3], item[0]))[2]

    def rows(self, frame, x0, centers=None):
        height = frame.shape[0]
        # 会话列表从窗口上部约 12% 处开始；旧值 1/6 会裁掉第一行标题，
        # 使首行未读只剩消息预览，无法匹配“文件传输助手”等真实会话名。
        offset = max(0, int(height * 0.12))
        left, right = 5, int(x0) - 4
        if centers:
            tolerance = max(36, int(x0 * 0.10))
            spans = []
            for center in sorted(int(value) for value in centers):
                top = max(offset, center - tolerance)
                bottom = min(height - 6, center + tolerance)
                if spans and top <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], bottom))
                else:
                    spans.append((top, bottom))
        else:
            spans = [(offset, height - 6)]
        rows = []
        for top, bottom in spans:
            if bottom <= top or right <= left:
                continue
            crop = frame[top:bottom, left:right]
            scale = 1.5 if centers else 1
            if scale != 1:
                crop = cv2.resize(crop, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
            raw = _text_boxes(self.reader, crop)
            adjusted = [
                (left / scale, top + y / scale, right / scale,
                 top + box_bottom / scale, text)
                for left, y, right, box_bottom, text in raw
            ]
            for line in _box_lines(adjusted, padding=5):
                for cluster in _box_clusters(line):
                    text = _join_cluster(cluster)
                    if text and normalize_title(text):
                        rows.append((min(item[1] for item in cluster), text))
                        break
        return sorted(rows, key=lambda item: item[0])

    def images(self, frame, area, text_lines=None):
        crop = frame[area.y_top:area.y_in, area.x0:area.x1]
        height, width = crop.shape[:2]
        if height < 80 or width < 120:
            return []
        background = np.asarray(area.background, dtype=np.int16)
        distance = np.abs(crop.astype(np.int16) - background).sum(axis=2)
        mask = (distance > 35).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        minimum_side = max(40, int(min(width, height) * 0.08))
        standard_minimum_side = max(56, int(min(width, height) * 0.10))
        margin = max(16, int(width * 0.035))
        candidates = []
        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            center_y = y + box_height / 2
            video_line = next((
                line for line in text_lines or []
                if _VIDEO_TEXT.search(line.text or "")
                and abs(float(line.y) - area.y_top - center_y)
                <= max(24, box_height * 0.8)
            ), None)
            is_video = video_line is not None
            required_side = minimum_side if is_video else standard_minimum_side
            if (required_side <= box_width <= int(width * 0.55)
                    and required_side <= box_height <= int(height * 0.55)
                    and 0.45 <= box_width / box_height <= 3.0
                    and x >= margin and x + box_width <= width - margin
                    and y >= 0 and y + box_height <= height - 8):
                candidates.append((box_width * box_height, x, y, box_width, box_height, is_video))
        found = []
        found_images = []
        for _, x, y, box_width, box_height, is_video in sorted(candidates, reverse=True):
            if any(abs(x - other[0]) < max(12, min(box_width, other[2]) // 2)
                   and abs(y - other[1]) < max(12, min(box_height, other[3]) // 2)
                   for other in found):
                continue
            region = crop[y:y + box_height, x:x + box_width]
            gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 80, 160)
            edge_ratio = float(np.count_nonzero(edges)) / edges.size
            sample = region[::4, ::4].reshape(-1, 3)
            colors, counts = np.unique(sample, axis=0, return_counts=True)
            dominant_ratio = float(counts.max()) / len(sample)
            center_y = y + box_height / 2
            overlaps_text = any(
                abs(float(line.y) - area.y_top - center_y) <= max(12, box_height * 0.35)
                for line in text_lines or []
            )
            if edge_ratio < 0.02 and dominant_ratio > 0.55 and overlaps_text and not is_video:
                continue
            kind = "in" if x + box_width / 2 < width / 2 else "out"
            media_type = "video" if is_video else "image"
            recognized_text = ""
            if is_video:
                recognized_text = " ".join(
                    text for _, text, _ in _texts(self.reader, region)
                ).strip()[:500]
            found.append((x, y, box_width, box_height))
            found_images.append(ChatImage(
                kind, float(y + box_height / 2 + area.y_top),
                _encode_image(region, media_type), media_type=media_type,
                recognized_text=recognized_text,
            ))
        return sorted(found_images, key=lambda image: image.y)

    @staticmethod
    def _same_label_text(original, refined):
        original = re.sub(r"\s+", "", original)
        refined = re.sub(r"\s+", "", refined)
        if not original or not refined:
            return False
        if original in refined:
            return True
        chars = iter(refined)
        return all(char in chars for char in original)

    def _read_sender_label(self, crop, bounds, fallback):
        left, top, right, bottom = (int(value) for value in bounds)
        pad_x, pad_y = 4, 3
        region = crop[max(0, top - pad_y):bottom + pad_y,
                     max(0, left - pad_x):right + pad_x]
        if region.size == 0:
            return fallback.strip()
        enlarged = cv2.resize(region, None, fx=3, fy=3,
                              interpolation=cv2.INTER_CUBIC)
        result, _ = self.reader(_region(enlarged), use_cls=False)
        texts = [text.strip() for _, text, score in result or []
                 if score >= 0.5 and text.strip()
                 and self._same_label_text(fallback, text.strip())]
        if not texts:
            return fallback.strip()
        return max(texts, key=lambda value: len(value))

    def messages(self, frame, area, short_text=False, group=False):
        crop = frame[area.y_top:area.y_in, area.x0:area.x1]
        detected, _ = self.reader(_region(crop), use_cls=False)
        bubble_width = max(8, int(crop.shape[1] * 0.30))
        short_width = max(6, int(crop.shape[1] * 0.03))
        bubbles = []
        sender_candidates = []
        loose_candidates = []
        for box, text, _ in detected or []:
            text = text.strip()
            bounds = _bounds(box)
            if not bounds or not text or _SYSTEM_TEXT.fullmatch("".join(text.split())):
                continue
            box_width = bounds[2] - bounds[0]
            center = (bounds[0] + bounds[2]) / 2 / max(1, crop.shape[1])
            file_like = bool(_FILE_NAME_TEXT.search(text))
            if (group and center < 0.55 and box_width < crop.shape[1] * 0.30
                    and 8 <= bounds[3] - bounds[1] <= 40 and len(text) <= 16
                    and not text.startswith("@")
                    and not re.search(r"[，。！？!?：:；;]", text)):
                loose_candidates.append((
                    int((bounds[1] + bounds[3]) / 2), int(bounds[0]), int(bounds[1]),
                    int(bounds[2]), int(bounds[3]), text,
                ))
            if (group and center < 0.55 and box_width < crop.shape[1] * 0.55
                    and _is_gray_sender_text(crop, bounds)):
                sender_candidates.append((
                    int((bounds[1] + bounds[3]) / 2), int(bounds[0]), int(bounds[1]),
                    int(bounds[2]), int(bounds[3]), text,
                ))
                continue
            if box_width < bubble_width and not file_like:
                # 时间戳和系统提示居中显示，短消息贴近左右两侧。
                if 0.34 <= center <= 0.66:
                    if group and center < 0.55:
                        sender_candidates.append((
                            int((bounds[1] + bounds[3]) / 2), int(bounds[0]), int(bounds[1]),
                            int(bounds[2]), int(bounds[3]), text,
                        ))
                    continue
                if not short_text and box_width < short_width:
                    if group and center < 0.55:
                        sender_candidates.append((
                            int((bounds[1] + bounds[3]) / 2), int(bounds[0]), int(bounds[1]),
                            int(bounds[2]), int(bounds[3]), text,
                        ))
                    continue
            left, top, right, bottom = (int(value) for value in bounds)
            kind = _message_kind(crop, bounds, crop.shape[1])
            bubbles.append((int((top + bottom) / 2), left, top, right, bottom, text, kind))
        if not bubbles:
            return []
        median_height = float(np.median([item[4] - item[2] for item in bubbles]))
        groups = []
        for bubble in sorted(bubbles, key=lambda item: item[0]):
            if (groups and bubble[6] == groups[-1][-1][6]
                    and bubble[0] - groups[-1][-1][0] <= max(6, median_height * 1.15)):
                groups[-1].append(bubble)
            else:
                groups.append([bubble])
        lines = []
        used_senders = set()
        for group_lines in groups:
            members = sorted(group_lines, key=lambda item: item[1])
            first = min(members, key=lambda item: item[2])
            sender = ""
            if group and first[6] == "in":
                label = _find_group_sender(
                    crop, first, sender_candidates, median_height, used_senders,
                )
                if label is None:
                    # 昵称灰度判定失败时退回几何匹配（短行、无标点、非 @ 开头）。
                    label = _find_group_sender(
                        crop, first, loose_candidates, median_height, used_senders,
                    )
                if label is not None:
                    sender = self._read_sender_label(crop, label[1:5], label[5])
                if not sender:
                    # 昵称行没被检测成文字：直接放大裁剪气泡上方区域再识别。
                    top = first[2]
                    y0 = max(0, top - 46)
                    y1 = max(y0 + 4, top - 2)
                    x0 = max(0, first[1] - 20)
                    x1 = min(crop.shape[1], first[1] + int(crop.shape[1] * 0.35))
                    strip = crop[y0:y1, x0:x1]
                    if strip.size:
                        result = _texts_scaled(self.reader, strip)
                        best = ""
                        for _, text, score in result or []:
                            value = str(text).strip()
                            if (score >= 0.5 and 2 <= len(value) <= 20
                                    and not re.search(r"[，。！？!?：:；;@]", value)
                                    and len(value) > len(best)):
                                best = value
                        if best:
                            sender = re.sub(r"[^\w㐀-鿿]+", "", best) or best
            lines.append(MessageLine(
                members[0][6], " ".join(item[5] for item in members),
                float(members[0][0] + area.y_top),
                float(min(item[1] for item in members) + area.x0),
                float(min(item[2] for item in members) + area.y_top),
                float(max(item[3] for item in members) + area.x0),
                float(max(item[4] for item in members) + area.y_top),
                sender=sender,
            ))
        enhanced = []
        for line in lines:
            if (not _FILE_NAME_TEXT.search(line.text) or _SIZE_TEXT.search(line.text)
                    or re.search(r"[。！？!?；;]", line.text)):
                enhanced.append(line)
                continue
            left = max(0, int(line.left - area.x0) - 20)
            top = max(0, int(line.top - area.y_top) - 15)
            right = min(crop.shape[1], int(line.right - area.x0) + 20)
            bottom = min(crop.shape[0], int(line.bottom - area.y_top) + 60)
            region = crop[top:bottom, left:right]
            if region.size == 0:
                enhanced.append(line)
                continue
            enlarged = cv2.resize(region, None, fx=3, fy=3,
                                  interpolation=cv2.INTER_CUBIC)
            result, _ = self.reader(_region(enlarged), use_cls=False)
            sizes = []
            for _, text, score in result or []:
                if score < 0.45:
                    continue
                match = _SIZE_TEXT.search(text.strip())
                if match and match.group(0) not in sizes:
                    sizes.append(match.group(0))
            if sizes:
                line = MessageLine(
                    line.kind, " ".join([line.text] + sizes), line.y,
                    line.left, line.top, line.right, line.bottom, sender=line.sender,
                )
            enhanced.append(line)
        return enhanced

    def document_text(self, frame, left=0, top=0, right=None, bottom=None):
        height, width = frame.shape[:2]
        left = max(0, int(left))
        top = max(0, int(top))
        right = min(width, int(right if right is not None else width))
        bottom = min(height, int(bottom if bottom is not None else height))
        if right - left < 40 or bottom - top < 30:
            return ""
        crop = frame[top:bottom, left:right]
        scale = 2 if crop.shape[0] <= 60 else 1
        prepared = _region(crop)
        if scale != 1:
            prepared = cv2.resize(prepared, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
        result, _ = self.reader(prepared, use_cls=False)
        detected = []
        for box, text, score in result or []:
            bounds = _bounds(box)
            if bounds and text.strip() and score >= 0.45:
                detected.append((bounds[1] / scale, text.strip(), bounds[3] / scale))
        return "\n".join("".join(line[1]) for line in _by_line(detected, padding=4))
