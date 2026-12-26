"""
包含两个MagicModel类中重复使用的方法和逻辑
"""
from typing import List, Dict, Any, Callable
from loguru import logger
from rapid_doc.utils.boxbase import bbox_distance, bbox_center_distance, is_in


def reduct_overlap(bboxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    去除重叠的bbox，保留不被其他bbox包含的bbox

    Args:
        bboxes: 包含bbox信息的字典列表

    Returns:
        去重后的bbox列表
    """
    N = len(bboxes)
    keep = [True] * N
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if is_in(bboxes[i]['bbox'], bboxes[j]['bbox']):
                keep[i] = False
    return [bboxes[i] for i in range(N) if keep[i]]


def _column_owner(subjects, bbox):
    """Prefer a single nearby, vertically aligned body over a narrow column gutter."""
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0 or x1 - x0 < y1 - y0:
        return None
    owner = None
    for i, subject in enumerate(subjects):
        left, top, right, bottom = subject["bbox"]
        gap = max(y0 - bottom, top - y1)
        if gap > 3 * (y1 - y0):
            continue
        overlap = min(x1, right) - max(x0, left)
        if overlap <= 0:
            continue
        if gap < 0 or overlap < 0.8 * (x1 - x0) or owner is not None:
            return None
        owner = i
    return owner


def _horizontally_near_table(bbox, table_bbox) -> bool:
    table_width = max(table_bbox[2] - table_bbox[0], 1.0)
    tolerance = max(12.0, table_width * 0.03)
    return not (bbox[2] < table_bbox[0] - tolerance or bbox[0] > table_bbox[2] + tolerance)


def _same_caption_line(first, second) -> bool:
    first_h = max(first[3] - first[1], 1.0)
    second_h = max(second[3] - second[1], 1.0)
    overlap = min(first[3], second[3]) - max(first[1], second[1])
    center_diff = abs((first[1] + first[3]) / 2.0 - (second[1] + second[3]) / 2.0)
    return overlap / min(first_h, second_h) >= 0.6 or center_diff <= max(first_h, second_h) * 0.5


def _stacked_table_caption_cluster_bbox(obj_idx: int, objects: list[dict], subjects: list[dict]) -> list[float]:
    """合并同一对候选表之间的堆叠表题簇，按整簇外框计算到上下表的距离。"""
    base = objects[obj_idx]["bbox"]
    left, top, right, bottom = float(base[0]), float(base[1]), float(base[2]), float(base[3])
    shared_tables = [s for s in subjects if _horizontally_near_table(base, s["bbox"])]
    if not shared_tables:
        return [left, top, right, bottom]

    # 按 y0 排序后，向两侧吸收紧邻的同栏表题（不跨过任何表格主体）。
    ordered = sorted(range(len(objects)), key=lambda i: (objects[i]["bbox"][1], objects[i]["bbox"][0]))
    pos = ordered.index(obj_idx)

    def has_table_between(upper_box, lower_box) -> bool:
        for t in shared_tables:
            tb = t["bbox"]
            if upper_box[3] <= tb[1] + 2.0 and tb[3] <= lower_box[1] + 2.0:
                return True
        return False

    for step in (-1, 1):
        cur = pos
        while 0 <= cur + step < len(ordered):
            nxt_idx = ordered[cur + step]
            cur_box = objects[ordered[cur]]["bbox"]
            nxt_box = objects[nxt_idx]["bbox"]
            next_tables = [t for t in shared_tables if _horizontally_near_table(nxt_box, t["bbox"])]
            if not next_tables:
                break
            upper, lower = (nxt_box, cur_box) if step < 0 else (cur_box, nxt_box)
            if has_table_between(upper, lower):
                break
            upper_h = max(upper[3] - upper[1], 1.0)
            lower_h = max(lower[3] - lower[1], 1.0)
            max_overlap = max(2.0, upper_h * 0.3)
            max_gap = max(12.0, max(upper_h, lower_h) * 1.5)
            gap = lower[1] - upper[3]
            if not (_same_caption_line(upper, lower) or (
                upper[1] + upper[3] < lower[1] + lower[3] and -max_overlap <= gap <= max_gap
            )):
                break
            shared_tables = next_tables
            left = min(left, float(nxt_box[0]))
            top = min(top, float(nxt_box[1]))
            right = max(right, float(nxt_box[2]))
            bottom = max(bottom, float(nxt_box[3]))
            cur += step
    return [left, top, right, bottom]


def _prefer_vertical_table_owner(
    obj_bbox, subjects: list[dict], *, object_kind: str
) -> int | None:
    """当表题/表注位于两张纵向相邻表之间时，按整簇外框距离与表题向后/表注向前规则决胜。"""
    if len(subjects) < 2:
        return None
    aligned = [i for i, s in enumerate(subjects) if _horizontally_near_table(obj_bbox, s["bbox"])]
    if len(aligned) < 2:
        return None
    distances = [(i, bbox_distance(obj_bbox, subjects[i]["bbox"])) for i in aligned]
    min_dist = min(d for _, d in distances)
    close = [i for i, d in distances if d - min_dist <= 2.0]
    if len(close) == 1:
        return close[0]
    if object_kind == "table_caption":
        # 表格 caption 位于两表之间且距离接近时，优先归属下方的表（后一表）。
        return max(close, key=lambda i: (subjects[i]["bbox"][1], subjects[i]["bbox"][0]))
    if object_kind == "table_footnote":
        # 表格 footnote 位于两表之间且距离接近时，优先归属上方的表（前一表）。
        return min(close, key=lambda i: (subjects[i]["bbox"][1], subjects[i]["bbox"][0]))
    return None


def tie_up_category_by_distance_v3(
        get_subjects_func: Callable,
        get_objects_func: Callable,
        extract_subject_func: Callable = None,
        extract_object_func: Callable = None,
        *,
        prefer_same_column: bool = True,
        object_kind: str | None = None,
):
    """
    通用的类别关联方法，用于将主体对象与客体对象进行关联

    参数:
        get_subjects_func: 函数，提取主体对象
        get_objects_func: 函数，提取客体对象
        extract_subject_func: 函数，自定义提取主体属性（默认使用bbox和其他属性）
        extract_object_func: 函数，自定义提取客体属性（默认使用bbox和其他属性）

    返回:
        关联后的对象列表
    """
    subjects = get_subjects_func()
    objects = get_objects_func()

    # 如果没有提供自定义提取函数，使用默认函数
    if extract_subject_func is None:
        extract_subject_func = lambda x: x
    if extract_object_func is None:
        extract_object_func = lambda x: x

    ret = []
    N, M = len(subjects), len(objects)
    subjects.sort(key=lambda x: x["bbox"][0] ** 2 + x["bbox"][1] ** 2)
    objects.sort(key=lambda x: x["bbox"][0] ** 2 + x["bbox"][1] ** 2)
    owners = (
        [_column_owner(subjects, obj["bbox"]) for obj in objects]
        if prefer_same_column else [None] * M
    )
    if object_kind in ("table_caption", "table_footnote") and N >= 2:
        for i in range(M):
            if owners[i] is not None:
                continue
            eval_bbox = (
                _stacked_table_caption_cluster_bbox(i, objects, subjects)
                if object_kind == "table_caption"
                else objects[i]["bbox"]
            )
            owners[i] = _prefer_vertical_table_owner(eval_bbox, subjects, object_kind=object_kind)

    OBJ_IDX_OFFSET = 10000
    SUB_BIT_KIND, OBJ_BIT_KIND = 0, 1

    all_boxes_with_idx = [(i, SUB_BIT_KIND, sub["bbox"][0], sub["bbox"][1]) for i, sub in enumerate(subjects)] + [
        (i + OBJ_IDX_OFFSET, OBJ_BIT_KIND, obj["bbox"][0], obj["bbox"][1]) for i, obj in enumerate(objects)
    ]
    seen_idx = set()
    seen_sub_idx = set()

    while N > len(seen_sub_idx):
        candidates = []
        for idx, kind, x0, y0 in all_boxes_with_idx:
            if idx in seen_idx:
                continue
            candidates.append((idx, kind, x0, y0))

        if len(candidates) == 0:
            break
        left_x = min([v[2] for v in candidates])
        top_y = min([v[3] for v in candidates])

        candidates.sort(key=lambda x: (x[2] - left_x) ** 2 + (x[3] - top_y) ** 2)

        fst_idx, fst_kind, left_x, top_y = candidates[0]
        fst_bbox = subjects[fst_idx]['bbox'] if fst_kind == SUB_BIT_KIND else objects[fst_idx - OBJ_IDX_OFFSET]['bbox']
        candidates.sort(
            key=lambda x: bbox_distance(fst_bbox, subjects[x[0]]['bbox']) if x[1] == SUB_BIT_KIND else bbox_distance(
                fst_bbox, objects[x[0] - OBJ_IDX_OFFSET]['bbox']))
        nxt = None

        for i in range(1, len(candidates)):
            if candidates[i][1] ^ fst_kind == 1:
                nxt = candidates[i]
                break
        if nxt is None:
            break

        if fst_kind == SUB_BIT_KIND:
            sub_idx, obj_idx = fst_idx, nxt[0] - OBJ_IDX_OFFSET
        else:
            sub_idx, obj_idx = nxt[0], fst_idx - OBJ_IDX_OFFSET

        pair_dis = bbox_distance(subjects[sub_idx]["bbox"], objects[obj_idx]["bbox"])
        nearest_dis = float("inf")
        for i in range(N):
            # 取消原先算法中 1对1 匹配的偏置
            # if i in seen_idx or i == sub_idx:continue
            nearest_dis = min(nearest_dis, bbox_distance(subjects[i]["bbox"], objects[obj_idx]["bbox"]))

        if (owners[obj_idx] is not None and owners[obj_idx] != sub_idx) or pair_dis >= 3 * nearest_dis:
            seen_idx.add(sub_idx)
            continue

        seen_idx.add(sub_idx)
        seen_idx.add(obj_idx + OBJ_IDX_OFFSET)
        seen_sub_idx.add(sub_idx)

        ret.append(
            {
                "sub_bbox": extract_subject_func(subjects[sub_idx]),
                "obj_bboxes": [extract_object_func(objects[obj_idx])],
                "sub_idx": sub_idx,
            }
        )

    for i in range(len(objects)):
        j = i + OBJ_IDX_OFFSET
        if j in seen_idx:
            continue
        seen_idx.add(j)
        nearest_dis, nearest_sub_idx = float("inf"), -1
        for k in range(len(subjects)):
            if owners[i] is not None and owners[i] != k:
                continue
            dis = bbox_distance(objects[i]["bbox"], subjects[k]["bbox"])
            if dis < nearest_dis:
                nearest_dis = dis
                nearest_sub_idx = k

        for k in range(len(subjects)):
            if k != nearest_sub_idx:
                continue
            if k in seen_sub_idx:
                for kk in range(len(ret)):
                    if ret[kk]["sub_idx"] == k:
                        ret[kk]["obj_bboxes"].append(extract_object_func(objects[i]))
                        break
            else:
                ret.append(
                    {
                        "sub_bbox": extract_subject_func(subjects[k]),
                        "obj_bboxes": [extract_object_func(objects[i])],
                        "sub_idx": k,
                    }
                )
            seen_sub_idx.add(k)
            seen_idx.add(k)

    for i in range(len(subjects)):
        if i in seen_sub_idx:
            continue
        ret.append(
            {
                "sub_bbox": extract_subject_func(subjects[i]),
                "obj_bboxes": [],
                "sub_idx": i,
            }
        )

    return ret


def _table_chain_has_caption_at_end(ordered_blocks: list[dict], pos: int, step: int) -> bool:
    """从表格向一侧跨过仅由表题连接的相邻表，判断最外侧是否有表题。"""
    visual_bodies = {"table_body", "image_body", "chart_body", "table", "image", "chart"}
    while True:
        cursor = pos + step
        while 0 <= cursor < len(ordered_blocks):
            kind = ordered_blocks[cursor].get("type")
            if kind not in ("caption", "table_caption"):
                break
            cursor += step
        if cursor == pos + step:
            return False
        if not 0 <= cursor < len(ordered_blocks):
            return True
        kind = ordered_blocks[cursor].get("type")
        if kind not in ("table_body", "table"):
            if step < 0 and kind in visual_bodies:
                return ordered_blocks[cursor - step].get("type") == "table_caption"
            return True
        pos = cursor


def tie_up_category_by_index(
        get_subjects_func: Callable,
        get_objects_func: Callable,
        extract_subject_func: Callable = None,
        extract_object_func: Callable = None,
        object_block_type: str = "object",
        include_bbox: bool = True,
        ordered_blocks: list[dict] | None = None,
):
    """
    基于index的类别关联方法，用于将主体对象与客体对象进行关联
    客体优先匹配给index最接近的主体，匹配优先级为：
    1. index差值（最高优先级）
    2. bbox边缘距离（相邻边距离）
    3. bbox中心点距离（最低优先级，作为最终tiebreaker）

    参数:
        get_subjects_func: 函数，提取主体对象
        get_objects_func: 函数，提取客体对象
        extract_subject_func: 函数，自定义提取主体属性（默认使用bbox和其他属性）
        extract_object_func: 函数，自定义提取客体属性（默认使用bbox和其他属性）

    返回:
        关联后的对象列表，按主体index升序排列
    """
    subjects = get_subjects_func()
    objects = get_objects_func()

    # 如果没有提供自定义提取函数，使用默认函数
    if extract_subject_func is None:
        extract_subject_func = lambda x: x
    if extract_object_func is None:
        extract_object_func = lambda x: x

    # 初始化结果字典，key为主体索引，value为关联信息
    result_dict = {}

    # 初始化所有主体
    for i, subject in enumerate(subjects):
        result_dict[i] = {
            "sub_bbox": extract_subject_func(subject),
            "obj_bboxes": [],
            "sub_idx": i,
        }

    # 提取所有客体的index集合，用于计算有效index差值
    object_indices = set(obj["index"] for obj in objects)

    def calc_effective_index_diff(obj_index: int, sub_index: int) -> int:
        """
        计算有效的index差值
        有效差值 = 绝对差值 - 区间内其他客体的数量
        即：如果obj_index和sub_index之间的差值是由其他客体造成的，则应该扣除这部分差值
        """
        if obj_index == sub_index:
            return 0

        start, end = min(obj_index, sub_index), max(obj_index, sub_index)
        abs_diff = end - start

        # 计算区间(start, end)内有多少个其他客体的index
        other_objects_count = 0
        for idx in range(start + 1, end):
            if idx in object_indices:
                other_objects_count += 1

        return abs_diff - other_objects_count

    # 为每个客体找到最匹配的主体
    for obj in objects:
        if len(subjects) == 0:
            # 如果没有主体，跳过客体
            continue

        obj_index = obj["index"]
        min_index_diff = float("inf")
        best_subject_indices = []

        # 找出有效index差值最小的所有主体
        for i, subject in enumerate(subjects):
            sub_index = subject["index"]
            index_diff = calc_effective_index_diff(obj_index, sub_index)

            if index_diff < min_index_diff:
                min_index_diff = index_diff
                best_subject_indices = [i]
            elif index_diff == min_index_diff:
                best_subject_indices.append(i)

        if len(best_subject_indices) == 1:
            best_subject_idx = best_subject_indices[0]
        # 如果有多个主体的index差值相同（最多两个），根据边缘距离进行筛选
        elif len(best_subject_indices) == 2:
            # 只有在包含bbox信息时才进行边缘距离的计算和比较，否则直接匹配第一个主体
            if include_bbox:
                # 计算所有候选主体的边缘距离
                edge_distances = [(idx, bbox_distance(obj["bbox"], subjects[idx]["bbox"])) for idx in best_subject_indices]
                edge_dist_diff = abs(edge_distances[0][1] - edge_distances[1][1])

                for idx, edge_dist in edge_distances:
                    logger.debug(f"Obj index: {obj_index}, Sub index: {subjects[idx]['index']}, Edge distance: {edge_dist}")

                if edge_dist_diff > 2:
                    # 边缘距离差值大于2，匹配边缘距离更小的主体
                    best_subject_idx = min(edge_distances, key=lambda x: x[1])[0]
                    logger.debug(f"Obj index: {obj_index}, edge_dist_diff > 2, matching to subject with min edge distance, index: {subjects[best_subject_idx]['index']}")
                elif object_block_type == "table_caption":
                    # 边缘距离差值<=2且为table_caption，匹配index更大的主体
                    best_subject_idx = max(best_subject_indices, key=lambda idx: subjects[idx]["index"])
                    logger.debug(f"Obj index: {obj_index}, edge_dist_diff <= 2 and table_caption, matching to later subject with index: {subjects[best_subject_idx]['index']}")
                elif object_block_type.endswith("footnote"):
                    # 边缘距离差值<=2且为footnote，匹配index更小的主体
                    best_subject_idx = min(best_subject_indices, key=lambda idx: subjects[idx]["index"])
                    logger.debug(f"Obj index: {obj_index}, edge_dist_diff <= 2 and footnote, matching to earlier subject with index: {subjects[best_subject_idx]['index']}")
                else:
                    # 边缘距离差值<=2 且不适用特殊匹配规则，使用中心点距离匹配
                    center_distances = [(idx, bbox_center_distance(obj["bbox"], subjects[idx]["bbox"])) for idx in best_subject_indices]
                    for idx, center_dist in center_distances:
                        logger.debug(f"Obj index: {obj_index}, Sub index: {subjects[idx]['index']}, Center distance: {center_dist}")
                    best_subject_idx = min(center_distances, key=lambda x: x[1])[0]
            else:
                if object_block_type == "table_caption":
                    if ordered_blocks:
                        pos_by_index = {b["index"]: p for p, b in enumerate(ordered_blocks) if "index" in b}
                        first_idx = min(best_subject_indices, key=lambda idx: subjects[idx]["index"])
                        last_idx = max(best_subject_indices, key=lambda idx: subjects[idx]["index"])
                        first_pos = pos_by_index.get(subjects[first_idx]["index"])
                        last_pos = pos_by_index.get(subjects[last_idx]["index"])
                        if first_pos is not None and last_pos is not None:
                            first_has_above = _table_chain_has_caption_at_end(ordered_blocks, first_pos, -1)
                            last_has_below = _table_chain_has_caption_at_end(ordered_blocks, last_pos, 1)
                            best_subject_idx = last_idx if (first_has_above or not last_has_below) else first_idx
                        else:
                            best_subject_idx = last_idx
                    else:
                        best_subject_idx = max(best_subject_indices, key=lambda idx: subjects[idx]["index"])
                else:
                    best_subject_idx = best_subject_indices[0]
        else:
            raise ValueError("More than two subjects have the same minimal index difference, which is unexpected.")

        # 将客体添加到最佳主体的obj_bboxes中
        result_dict[best_subject_idx]["obj_bboxes"].append(extract_object_func(obj))

    # 转换为列表并按主体index排序
    ret = list(result_dict.values())
    ret.sort(key=lambda x: x["sub_idx"])

    return ret
