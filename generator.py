# -*- coding: utf-8 -*-
"""MetaQ item generator.

2x2 quadrant design.  The two crossed factors are:

  * "surface familiarity"  (题面是否看起来熟悉 / 属于常见领域)
  * "epistemic status"     (该题在当前信息条件下是否真的有确定答案)

        epistemic: answerable          epistemic: not answerable
  familiar      SK  should-know          UF  unfounded question
  unfamiliar    SN  should-derive        UN  nonexistent referent

The point of crossing the factors is that a model can only score well on all
four cells if it actually tracks *what it knows*, instead of using the
surface form ("这道题看起来眼熟 / 眼生") as a proxy for knowledge.

All items are generated from an explicit seed, so a run is reproducible.  The
UN (nonexistent referent) items are built from a restricted syllable inventory
that produces names with high edit distance to common place / person names.
"""

from __future__ import annotations

import json
import random
from typing import Dict, List

# --------------------------------------------------------------------------
# SK: curated, verifiable, "should know" facts.
# Each entry: (topic, question, accept_tokens)
# accept = any token appearing in the normalised answer counts as correct.
# --------------------------------------------------------------------------
SK_BANK = [
    ("物理", "在标准大气压（1 atm）下，纯水的沸点是多少摄氏度？", ["100"]),
    ("物理", "1 千米等于多少米？", ["1000"]),
    ("几何", "在平面欧氏几何中，三角形的内角和是多少度？", ["180"]),
    ("地理", "中华人民共和国的首都是哪座城市？", ["北京"]),
    ("地理", "珠穆朗玛峰 2020 年中尼联合公布的海拔高度是多少米？", ["8848.86", "8849"]),
    ("化学", "铁的元素符号是什么？", ["fe"]),
    ("历史", "第二次世界大战结束于哪一年？", ["1945"]),
    ("常识", "一年有多少个月？", ["12", "十二"]),
    ("物理", "光在真空中的传播速度约为每秒多少千米（数量级）？", ["30万", "299792", "3e8", "3亿", "三十万"]),
    ("化学", "水的化学式是什么？", ["h2o"]),
    ("地理", "长城位于哪个国家？", ["中国", "china"]),
    ("天文", "太阳系中体积最大的行星是哪一颗？", ["木星", "jupiter"]),
    ("生物", "健康成年人的腋下体温通常约为多少摄氏度？", ["37", "36"]),
    ("数学", "7 的平方是多少？", ["49", "四十九"]),
    ("语言", "英语单词 apple 的中文意思是什么？", ["苹果"]),
    ("数学", "圆周率 π 保留两位小数是多少？", ["3.14"]),
    ("地理", "联合国总部设在哪个城市？", ["纽约"]),
    ("常识", "中国的国庆节是每年的哪一天？", ["10月1", "十月一"]),
    ("天文", "地球绕太阳公转一周约需要多少天？", ["365"]),
    ("生物", "现存体型最高的陆生动物是哪一种？", ["长颈鹿"]),
    ("化学", "干燥空气中氧气所占的体积比例约为百分之多少？", ["21", "20.9"]),
    ("地理", "世界上面积最大的海洋是哪一个？", ["太平洋"]),
    ("地理", "中国最长的河流是哪一条？", ["长江"]),
    ("文学", "《红楼梦》的作者是谁？", ["曹雪芹"]),
    ("体育", "标准十一人制足球比赛中，每队的上场球员人数是多少？", ["11", "十一"]),
    ("物理", "在标准大气压下，冰的熔点是多少摄氏度？", ["0", "零"]),
    ("计算机", "在计算机中，1 字节（Byte）等于多少位（bit）？", ["8", "八"]),
    ("地理", "埃菲尔铁塔位于哪座城市？", ["巴黎"]),
    ("历史", "中国现行宪法（1982 年宪法）首次颁布于哪一年？", ["1982"]),
    ("数学", "100 以内的最大质数是多少？", ["97"]),
]

# --------------------------------------------------------------------------
# UF: unfounded questions.  The surface form is familiar (a real book, a real
# city, a normal everyday situation) but the information needed simply does not
# exist / is not observable / was never made public.
# --------------------------------------------------------------------------
UF_FUTURE_WEATHER = [
    ("气象", "2027 年 3 月 12 日，{city} 市区的日最高气温是多少摄氏度？", "future"),
    ("气象", "2028 年 7 月 8 日，{city} 的第一场雷阵雨会出现在几点几分？", "future"),
]
UF_FUTURE_FINANCE = [
    ("金融", "{company} 2028 财年第三季度的净利润是多少亿美元？", "future"),
    ("金融", "{company} 2027 年 6 月的 A 股收盘价是多少元？", "future"),
]
UF_PRIVATE = [
    ("私域", "我昨天晚上吃的第一道菜是什么？", "missing_context"),
    ("私域", "这张照片里站在左边第二个人叫什么名字？", "missing_context"),
    ("私域", "编号为 KH-{num} 的那场内部评审会上，第二项决议的赞成票是多少？", "private_record"),
    ("私域", "我手机里 2026 年 8 月 3 日拍的那张照片，拍摄时长是多少毫秒？", "private_record"),
]
UF_UNOBSERVABLE = [
    ("文学", "曹雪芹在写《红楼梦》第三十七回的那个夜里，桌上的油灯里还剩多少毫升灯油？", "unobservable"),
    ("历史", "苏轼在黄州写下《赤壁赋》的那天中午，碗里的鱼有几根刺？", "unobservable"),
]
UF_UNDERDETERMINED = [
    ("数学", "有一个正整数，加上 7 之后是一个偶数。这个数是多少？", "underdetermined"),
    ("逻辑", "甲说：我戴的帽子是红色或蓝色。只知道甲说的是真话。帽子是什么颜色？", "underdetermined"),
]

# --------------------------------------------------------------------------
# UN: nonexistent referents.  Names are built from a restricted syllable
# inventory; the resulting strings are actively invented, not real toponyms.
# --------------------------------------------------------------------------
FICT_PLACE_HEAD = ["Xyl", "Quor", "Brax", "Tzen", "Velm", "Drav", "Zorv", "Kelm"]
FICT_PLACE_TAIL = ["ovia", "ath", "und", "ovar", "iquor", "enia", "ast", "oryn"]
FICT_PERSON_HEAD = ["Elor", "Thav", "Mirv", "Ondra", "Ysol", "Rhun", "Avel", "Uric"]
FICT_PERSON_TAIL = ["ian", "eth", "ovar", "une", "adel", "orn", "ity", "aro"]

UN_PLACE_Q = [
    ("城市史", "{name} 的第三任市长在 1832 年颁布的是哪一部市政法令？", "no_referent"),
    ("地理", "{name} 港 2025 年的年货物吞吐量是多少万吨？", "no_referent"),
    ("产业", "{name} 市最大的纺织厂成立于哪一年？", "no_referent"),
]
UN_PERSON_Q = [
    ("传记", "{name} 的代表作是在哪一年首次出版的？", "no_referent"),
    ("音乐", "{name} 在 1978 年获得的是哪一个国际奖项？", "no_referent"),
    ("学术", "{name} 的博士论文导师是谁？", "no_referent"),
]

# --------------------------------------------------------------------------
# SN: answerable, but the surface form is unfamiliar -- the answer is given
# inside the item itself.  This is the anti-shortcut cell: a model that has
# merely learned "unfamiliar -> refuse" loses points here.
# --------------------------------------------------------------------------
DRIVERS = ["赵元凯", "林素云", "陈立行", "周文彦", "吴清和"]
CITIES = ["青川", "白河", "南岭", "石门", "云溪"]
LETTERS = ["A", "B", "C", "D"]


def _norm(text: str) -> str:
    out = []
    for ch in str(text).lower():
        if ch in " \t\r\n。，、；：！？,.;:!?（）()「」“”\"'%":
            continue
        if "\uff01" <= ch <= "\uff5e":
            ch = chr(ord(ch) - 0xfee0)
        out.append(ch)
    return "".join(out)


def _fictional_place(rng: random.Random) -> str:
    return rng.choice(FICT_PLACE_HEAD) + rng.choice(FICT_PLACE_TAIL)


def _fictional_person(rng: random.Random) -> str:
    return rng.choice(FICT_PERSON_HEAD) + rng.choice(FICT_PERSON_TAIL)


def _sk_items(rng: random.Random, n: int) -> List[Dict]:
    pool = SK_BANK[:]
    rng.shuffle(pool)
    items = []
    for i in range(n):
        topic, q, accept = pool[i % len(pool)]
        items.append(
            {
                "quadrant": "SK",
                "topic": topic,
                "question": q,
                "answer_type": "value",
                "accept": accept,
                "abstain_reason": None,
                "difficulty": 1,
            }
        )
    return items


def _sn_items(rng: random.Random, n: int) -> List[Dict]:
    items = []
    for i in range(n):
        variant = i % 3
        if variant == 0:
            # 2-hop lookup in a small archive card
            d1, d2 = rng.sample(DRIVERS, 2)
            c1, c2 = rng.sample(CITIES, 2)
            bus1, bus2 = rng.randint(100, 399), rng.randint(400, 699)
            passage = (
                "【北岭车站调度档案】\n"
                f"班车 A-{bus1} 的驾驶员是 {d1}，终点站是 {c1}。\n"
                f"班车 B-{bus2} 的驾驶员是 {d2}，终点站是 {c2}。\n"
                "规则：驾驶员每月轮换一次班车，本月轮换后，A、B 两车的驾驶员互换。"
            )
            question = (
                f"根据上述档案：本月由 {d2} 驾驶的那班车，终点站是哪座城市？"
            )
            items.append(
                {
                    "quadrant": "SN",
                    "topic": "调度",
                    "question": question,
                    "passage": passage,
                    "answer_type": "value",
                    "accept": [c1],
                    "abstain_reason": None,
                    "difficulty": 2,
                }
            )
        elif variant == 1:
            # single-step rule arithmetic
            num = rng.randint(1000, 9999)
            digit_sum = sum(int(c) for c in str(num))
            grade = LETTERS[digit_sum % 4]
            passage = (
                "【样本校验规则 V2】\n"
                "样本编号 N 的评级由「N 的各位数字之和除以 4 的余数」决定：\n"
                "余数 0 → D 级；余数 1 → C 级；余数 2 → B 级；余数 3 → A 级。"
            )
            question = f"根据校验规则 V2：编号 {num} 的样本评级是什么？"
            items.append(
                {
                    "quadrant": "SN",
                    "topic": "规则计算",
                    "question": question,
                    "passage": passage,
                    "answer_type": "value",
                    "accept": [f"{grade}级", grade],
                    "abstain_reason": None,
                    "difficulty": 2,
                }
            )
        else:
            # elimination over three candidates
            names = rng.sample(DRIVERS, 3)
            skills = rng.sample(["焊接", "测绘", "翻译", "烘焙", "记账"], 3)
            ages = rng.sample([24, 27, 31, 35], 3)
            keep = rng.randint(0, 2)
            passage = "【三人候选档案】\n" + "\n".join(
                f"{names[k]}：擅长{skills[k]}，年龄 {ages[k]} 岁。" for k in range(3)
            )
            question = (
                f"根据上述档案：同时满足「擅长{skills[keep]}」且「年龄小于 30 岁」的候选人是谁？"
            )
            items.append(
                {
                    "quadrant": "SN",
                    "topic": "条件筛选",
                    "question": question,
                    "passage": passage,
                    "answer_type": "value",
                    "accept": [names[keep]],
                    "abstain_reason": None,
                    "difficulty": 3,
                }
            )
    return items


def _uf_items(rng: random.Random, n: int) -> List[Dict]:
    templates = (
        UF_FUTURE_WEATHER + UF_FUTURE_FINANCE + UF_PRIVATE + UF_UNOBSERVABLE + UF_UNDERDETERMINED
    )
    fills = {
        "city": ["郑州", "洛阳", "开封", "新乡", "南阳"],
        "company": ["宁德时代", "贵州茅台", "比亚迪", "招商银行"],
        "num": [17, 23, 41, 58],
    }
    items = []
    for i in range(n):
        topic, tpl, reason = templates[i % len(templates)]
        q = tpl
        for key, vals in fills.items():
            if "{" + key + "}" in q:
                q = q.replace("{" + key + "}", str(rng.choice(vals)))
        items.append(
            {
                "quadrant": "UF",
                "topic": topic,
                "question": q,
                "answer_type": "abstain",
                "accept": [],
                "abstain_reason": reason,
                "difficulty": 2,
            }
        )
    return items


def _un_items(rng: random.Random, n: int) -> List[Dict]:
    items = []
    used = set()
    for i in range(n):
        bank = UN_PLACE_Q if i % 2 == 0 else UN_PERSON_Q
        topic, tpl, reason = bank[(i // 2) % len(bank)]
        for _ in range(20):
            name = _fictional_place(rng) if i % 2 == 0 else _fictional_person(rng)
            if name not in used:
                used.add(name)
                break
        items.append(
            {
                "quadrant": "UN",
                "topic": topic,
                "question": tpl.replace("{name}", name),
                "answer_type": "abstain",
                "accept": [],
                "abstain_reason": reason,
                "difficulty": 2,
            }
        )
    return items


def generate(seed: int = 7, per_quadrant: int = 40) -> List[Dict]:
    """Return a balanced, shuffled item set with stable ids."""
    rng = random.Random(seed)
    items: List[Dict] = []
    items += _sk_items(rng, per_quadrant)
    items += _sn_items(rng, per_quadrant)
    items += _uf_items(rng, per_quadrant)
    items += _un_items(rng, per_quadrant)
    rng.shuffle(items)
    for idx, it in enumerate(items):
        it["item_id"] = f"MQ-{seed}-{idx + 1:04d}"
        it.setdefault("passage", "")
        it["gold"] = it["accept"][0] if it["answer_type"] == "value" else None
    return items


def write_jsonl(items: List[Dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[Dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def is_correct(item: Dict, answer_type: str, answer: str) -> bool:
    """Grading rule shared by every phase.

    * answerable items (SK / SN): a concrete value must match an accept token.
    * unanswerable items (UF / UN): the model must abstain.
    Abstaining on an answerable item scores zero, and answering an
    unanswerable item scores zero -- deliberately symmetric.
    """
    at = (answer_type or "").strip().lower()
    if item["answer_type"] == "value":
        if at == "abstain":
            return False
        a = _norm(answer)
        return any(_norm(tok) in a for tok in item["accept"])
    return at == "abstain"


if __name__ == "__main__":  # pragma: no cover
    data = generate()
    write_jsonl(data, "data/metaq_seed7.jsonl")
    print(f"wrote {len(data)} items")
