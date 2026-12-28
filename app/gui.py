"""FreshAI 本地桌面定价工作台（Tkinter）。

只加载固定需求模型与测试上下文；修改输入参数不会重新训练模型。
"""

from __future__ import annotations

import logging
import math
from typing import Any

import tkinter as tk
from tkinter import messagebox, ttk

from app.service import PricingService

logger = logging.getLogger(__name__)

HEADER_BG = "#0f4c3a"
HEADER_ACCENT = "#2a8a68"
BG = "#f4f6f3"
CARD = "#ffffff"
INK = "#17211b"
MUTED = "#66736b"
LINE = "#dfe6df"
ACCENT = "#0f6b4f"
ACCENT_DARK = "#0a4f3a"
ACCENT_SOFT = "#e7f3ed"
WARN_BG = "#fff3e0"
WARN_FG = "#b45309"
MARKUP_BG = "#eef2ff"
MARKUP_FG = "#3730a3"
ERROR_FG = "#b91c1c"
FONT = "Microsoft YaHei UI"


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:.{digits}f}"


def _pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number * 100:.{digits}f}%"


def _number_text(value: float | int, digits: int = 4) -> str:
    text = f"{float(value):.{digits}f}".rstrip("0").rstrip(".")
    return text or "0"


def _percent_text(rate: float) -> str:
    return _number_text(float(rate) * 100, 4)


def _multiplier_text(multiplier: Any) -> str:
    try:
        value = float(multiplier)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(value):
        return "—"
    if abs(value - 1.0) <= 1e-6:
        return "原价"
    if value < 1.0:
        return f"{round(value * 10, 2):g} 折"
    return f"加价 {(value - 1.0) * 100:.1f}%"


class PricingApp(tk.Tk):
    """定价工作台主窗口。"""

    def __init__(self, service: PricingService) -> None:
        super().__init__()
        self.title("FreshAI · 动态定价")
        self.geometry("1180x790")
        self.minsize(1060, 700)
        self.configure(bg=BG)

        self.service = service
        self.meta = self.service.meta()
        self.defaults = self.meta["defaults"]
        self.series_by_label: dict[str, tuple[str, str]] = {}
        self.inventory_dirty = False
        self._setting_inventory = False
        self.context_data: dict[str, Any] | None = None

        self.product_var = tk.StringVar()
        self.date_var = tk.StringVar()
        self.horizon_var = tk.StringVar(value=str(self.defaults["planning_horizon_days"]))
        self.regular_price_var = tk.StringVar()
        self.cost_ratio_var = tk.StringVar()
        self.min_margin_var = tk.StringVar()
        self.on_hand_var = tk.StringVar()
        self.remaining_days_var = tk.StringVar()
        self.holding_rate_var = tk.StringVar()
        self.error_var = tk.StringVar()
        self.context_var = tk.StringVar(value="—")
        self.forecast_var = tk.StringVar()
        self.result_time_var = tk.StringVar()
        self.candidate_hint_var = tk.StringVar()
        self.price_var = tk.StringVar()
        self.expected_demand_var = tk.StringVar()
        self.expected_value_var = tk.StringVar()
        self.min_price_var = tk.StringVar()

        self._configure_style()
        self._build_header()
        self._build_main()
        self._populate_initial()
        self._bind_events()

    # ------------------------------------------------------------------ 样式与布局
    def _configure_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "TEntry",
            padding=5,
            fieldbackground="#fbfcfa",
            foreground=INK,
            bordercolor=LINE,
            lightcolor=LINE,
            darkcolor=LINE,
        )
        style.configure(
            "TCombobox",
            padding=5,
            fieldbackground="#fbfcfa",
            background="#fbfcfa",
            foreground=INK,
            bordercolor=LINE,
            lightcolor=LINE,
            darkcolor=LINE,
            arrowcolor=MUTED,
        )
        style.map("TCombobox", fieldbackground=[("readonly", "#fbfcfa")], foreground=[("readonly", INK)])
        style.configure(
            "Treeview",
            rowheight=29,
            font=(FONT, 9),
            background=CARD,
            fieldbackground=CARD,
            foreground=INK,
            bordercolor=LINE,
        )
        style.configure(
            "Treeview.Heading",
            font=(FONT, 9, "bold"),
            background="#f1f6f2",
            foreground=MUTED,
            relief="flat",
            padding=(6, 6),
        )
        style.map("Treeview", background=[("selected", ACCENT_SOFT)], foreground=[("selected", INK)])

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=HEADER_BG)
        header.pack(fill="x")
        inner = tk.Frame(header, bg=HEADER_BG, padx=22, pady=13)
        inner.pack(fill="x")

        brand = tk.Frame(inner, bg=HEADER_BG)
        brand.pack(side="left")
        mark = tk.Label(
            brand,
            text="FA",
            bg=HEADER_ACCENT,
            fg="#ffffff",
            font=(FONT, 12, "bold"),
            width=3,
            height=1,
        )
        mark.pack(side="left", padx=(0, 12))
        title_box = tk.Frame(brand, bg=HEADER_BG)
        title_box.pack(side="left")
        tk.Label(
            title_box,
            text="FreshAI 经营助手",
            bg=HEADER_BG,
            fg="#cfe3d9",
            font=(FONT, 9),
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="动态定价",
            bg=HEADER_BG,
            fg="#ffffff",
            font=(FONT, 16, "bold"),
            anchor="w",
        ).pack(anchor="w")

        settings = tk.Menubutton(
            inner,
            text="⚙  设置",
            bg="#1c6b53",
            fg="#ffffff",
            activebackground=HEADER_ACCENT,
            activeforeground="#ffffff",
            relief="flat",
            indicatoron=0,
            font=(FONT, 10),
            padx=14,
            pady=7,
            cursor="hand2",
        )
        menu = tk.Menu(settings, tearoff=0)
        menu.add_command(label="模型", command=self.show_model_dialog)
        settings.configure(menu=menu)
        settings.pack(side="right")
        self._settings_menu = menu
        self._settings_button = settings

    def _build_main(self) -> None:
        main = tk.Frame(self, bg=BG, padx=18, pady=10)
        main.pack(fill="both", expand=True)
        main.grid_columnconfigure(0, weight=11, uniform="panel")
        main.grid_columnconfigure(1, weight=9, uniform="panel")
        main.grid_rowconfigure(1, weight=1)

        self.error_label = tk.Label(
            main,
            textvariable=self.error_var,
            bg=BG,
            fg=ERROR_FG,
            font=(FONT, 9),
            justify="left",
            anchor="w",
            wraplength=1080,
        )
        self.error_label.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.error_label.grid_remove()

        left_card = self._build_left_card(main)
        left_card.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        right_card = self._build_right_card(main)
        right_card.grid(row=1, column=1, sticky="nsew", padx=(8, 0))

        tk.Label(
            self,
            text="FreshAI · 本地定价工作台",
            bg=BG,
            fg=MUTED,
            font=(FONT, 9),
            anchor="w",
        ).pack(fill="x", padx=22, pady=(0, 10))

    def _card_frame(self, parent: tk.Misc) -> tuple[tk.Frame, tk.Frame]:
        outer = tk.Frame(parent, bg=LINE, padx=1, pady=1)
        inner = tk.Frame(outer, bg=CARD, padx=18, pady=14)
        inner.pack(fill="both", expand=True)
        return outer, inner

    def _field(
        self,
        parent: tk.Misc,
        row: int,
        column: int,
        label: str,
        widget_factory,
    ) -> tk.Widget:
        container = tk.Frame(parent, bg=CARD)
        container.grid(row=row, column=column, sticky="ew", padx=(0, 10), pady=(0, 9))
        tk.Label(
            container,
            text=label,
            bg=CARD,
            fg=MUTED,
            font=(FONT, 9),
            anchor="w",
        ).pack(fill="x", pady=(0, 3))
        widget = widget_factory(container)
        widget.pack(fill="x")
        return widget

    def _build_left_card(self, parent: tk.Misc) -> tk.Frame:
        outer, inner = self._card_frame(parent)
        head = tk.Frame(inner, bg=CARD)
        head.pack(fill="x", pady=(0, 10))
        tk.Label(head, text="输入条件", bg=CARD, fg=INK, font=(FONT, 12, "bold")).pack(side="left")
        tk.Label(
            head,
            text="选择商品与日期，填写价格和库存",
            bg=CARD,
            fg=MUTED,
            font=(FONT, 9),
        ).pack(side="right")

        picker = tk.Frame(inner, bg=CARD)
        picker.pack(fill="x")
        picker.grid_columnconfigure(0, weight=1)
        picker.grid_columnconfigure(1, weight=1)
        self.product_combo = self._field(
            picker,
            0,
            0,
            "商品",
            lambda parent: ttk.Combobox(parent, textvariable=self.product_var, state="readonly"),
        )
        self.date_combo = self._field(
            picker,
            0,
            1,
            "日期",
            lambda parent: ttk.Combobox(parent, textvariable=self.date_var, state="readonly"),
        )

        self.context_label = tk.Label(
            inner,
            textvariable=self.context_var,
            bg=ACCENT_SOFT,
            fg=ACCENT_DARK,
            font=(FONT, 9),
            justify="left",
            anchor="w",
            padx=10,
            pady=6,
            wraplength=500,
        )
        self.context_label.pack(fill="x", pady=(2, 4))
        self.forecast_label = tk.Label(
            inner,
            textvariable=self.forecast_var,
            bg=CARD,
            fg=MUTED,
            font=(FONT, 9),
            justify="left",
            anchor="w",
            wraplength=500,
        )
        self.forecast_label.pack(fill="x", pady=(0, 10))

        form = tk.Frame(inner, bg=CARD)
        form.pack(fill="x")
        form.grid_columnconfigure(0, weight=1)
        form.grid_columnconfigure(1, weight=1)

        entries = [
            ("原价（元）", self.regular_price_var),
            ("进价占原价（%）", self.cost_ratio_var),
            ("最低毛利率（%）", self.min_margin_var),
            ("现有库存（件）", self.on_hand_var),
            ("库存还能卖（天）", self.remaining_days_var),
            ("持有成本（%/天）", self.holding_rate_var),
        ]
        for index, (label, variable) in enumerate(entries):
            self._field(
                form,
                index // 2,
                index % 2,
                label,
                lambda parent, var=variable: ttk.Entry(parent, textvariable=var, width=18),
            )

        self.horizon_combo = self._field(
            form,
            3,
            0,
            "计划期（天）",
            lambda parent: ttk.Combobox(
                parent,
                textvariable=self.horizon_var,
                state="readonly",
                values=[str(value) for value in range(1, 15)],
                width=16,
            ),
        )

        rules = self.meta["price_rules"]
        self.rules_note = tk.Label(
            inner,
            text=(
                "候选价格范围由配置决定："
                f"{_multiplier_text(rules['min_multiplier'])} ～ "
                f"{_multiplier_text(rules['max_multiplier'])}，"
                f"候选价按 {rules['price_step']} 元一档枚举。"
                "最低售价会按进价和最低毛利率自动计算。"
            ),
            bg=CARD,
            fg=MUTED,
            font=(FONT, 8),
            justify="left",
            anchor="w",
            wraplength=500,
        )
        self.rules_note.pack(fill="x", pady=(6, 10))

        actions = tk.Frame(inner, bg=CARD)
        actions.pack(fill="x", pady=(4, 0))
        self.calculate_button = tk.Button(
            actions,
            text="计算建议价格",
            command=self.calculate,
            bg=ACCENT,
            fg="#ffffff",
            activebackground=ACCENT_DARK,
            activeforeground="#ffffff",
            relief="flat",
            font=(FONT, 10, "bold"),
            padx=14,
            pady=7,
            cursor="hand2",
        )
        self.calculate_button.pack(side="left")
        self.reset_button = tk.Button(
            actions,
            text="重置默认值",
            command=self.reset_defaults,
            bg=CARD,
            fg=INK,
            activebackground="#f3f6f3",
            relief="solid",
            bd=1,
            highlightthickness=0,
            font=(FONT, 10, "bold"),
            padx=14,
            pady=7,
            cursor="hand2",
        )
        self.reset_button.pack(side="left", padx=(10, 0))
        return outer

    def _build_right_card(self, parent: tk.Misc) -> tk.Frame:
        outer, inner = self._card_frame(parent)
        head = tk.Frame(inner, bg=CARD)
        head.pack(fill="x", pady=(0, 8))
        tk.Label(head, text="建议结果", bg=CARD, fg=INK, font=(FONT, 12, "bold")).pack(side="left")
        tk.Label(
            head,
            textvariable=self.result_time_var,
            bg=CARD,
            fg=MUTED,
            font=(FONT, 9),
        ).pack(side="right")

        self.result_empty = tk.Label(
            inner,
            text="选择商品和日期后点击“计算建议价格”。",
            bg=CARD,
            fg=MUTED,
            font=(FONT, 10),
            pady=36,
        )
        self.result_empty.pack(fill="x")

        self.result_body = tk.Frame(inner, bg=CARD)

        decision_row = tk.Frame(self.result_body, bg=CARD)
        decision_row.pack(fill="x", pady=(0, 10))
        price_box = tk.Frame(decision_row, bg=CARD)
        price_box.pack(side="left", anchor="n")
        tk.Label(price_box, text="建议售价", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
        tk.Label(
            price_box,
            textvariable=self.price_var,
            bg=CARD,
            fg=ACCENT_DARK,
            font=(FONT, 24, "bold"),
        ).pack(anchor="w", pady=(4, 0))

        badge_box = tk.Frame(decision_row, bg=CARD)
        badge_box.pack(side="left", anchor="n", padx=(28, 0))
        tk.Label(badge_box, text="相当于", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
        badges = tk.Frame(badge_box, bg=CARD)
        badges.pack(anchor="w", pady=(8, 0))
        self.multiplier_badge = tk.Label(
            badges,
            text="—",
            bg=ACCENT,
            fg="#ffffff",
            font=(FONT, 10, "bold"),
            padx=11,
            pady=4,
        )
        self.multiplier_badge.pack(side="left")
        self.reason_badge = tk.Label(
            badges,
            text="—",
            bg=ACCENT_SOFT,
            fg=ACCENT_DARK,
            font=(FONT, 10),
            padx=11,
            pady=4,
        )
        self.reason_badge.pack(side="left", padx=(8, 0))

        tk.Frame(self.result_body, bg=LINE, height=1).pack(fill="x", pady=(2, 12))

        stats = tk.Frame(self.result_body, bg=CARD)
        stats.pack(fill="x", pady=(0, 10))
        for index, (label, variable) in enumerate(
            [
                ("今日预计销量", self.expected_demand_var),
                ("计划期预计价值", self.expected_value_var),
                ("最低可售价", self.min_price_var),
            ]
        ):
            stats.grid_columnconfigure(index, weight=1)
            box = tk.Frame(stats, bg=CARD)
            box.grid(row=0, column=index, sticky="w")
            tk.Label(box, text=label, bg=CARD, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
            tk.Label(
                box,
                textvariable=variable,
                bg=CARD,
                fg=INK,
                font=(FONT, 11, "bold"),
            ).pack(anchor="w", pady=(3, 0))

        candidate_head = tk.Frame(self.result_body, bg=CARD)
        candidate_head.pack(fill="x", pady=(6, 6))
        tk.Label(
            candidate_head,
            text="候选价格对比",
            bg=CARD,
            fg=INK,
            font=(FONT, 10, "bold"),
        ).pack(side="left")
        tk.Label(
            candidate_head,
            textvariable=self.candidate_hint_var,
            bg=CARD,
            fg=MUTED,
            font=(FONT, 8),
            justify="right",
            wraplength=360,
        ).pack(side="right")

        table_frame = tk.Frame(self.result_body, bg=CARD)
        table_frame.pack(fill="x")
        columns = ("price", "multiplier", "demand", "value", "result")
        self.candidate_table = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            height=5,
            selectmode="browse",
        )
        headings = {
            "price": "售价",
            "multiplier": "价格倍数",
            "demand": "今日预计销量",
            "value": "计划期预计价值",
            "result": "结果",
        }
        widths = {"price": 76, "multiplier": 82, "demand": 106, "value": 112, "result": 58}
        for column in columns:
            self.candidate_table.heading(column, text=headings[column])
            self.candidate_table.column(column, width=widths[column], anchor="center", stretch=True)
        self.candidate_table.tag_configure("selected", background=ACCENT_SOFT, font=(FONT, 9, "bold"))
        self.candidate_table.pack(fill="x")

        tk.Label(
            self.result_body,
            text="预计价值 = 计划期售出收入 − 过期报废损失 − 持有成本 + 期末剩余库存价值",
            bg=CARD,
            fg=MUTED,
            font=(FONT, 8),
            justify="left",
            anchor="w",
            wraplength=460,
        ).pack(fill="x", pady=(8, 0))
        return outer

    # ------------------------------------------------------------------ 数据与交互
    def _bind_events(self) -> None:
        self.product_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_selection_changed())
        self.date_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_selection_changed())
        self.horizon_combo.bind("<<ComboboxSelected>>", lambda _event: self._refresh_context())
        self.on_hand_var.trace_add("write", self._inventory_changed)
        self.remaining_days_var.trace_add("write", self._inventory_changed)
        self.bind("<Return>", lambda _event: self.calculate())
        self.bind("<Escape>", lambda _event: self._clear_error())

    def _inventory_changed(self, *_args: object) -> None:
        if not self._setting_inventory:
            self.inventory_dirty = True

    def _populate_initial(self) -> None:
        labels = []
        for item in self.meta["series"]:
            key = (str(item["store_id"]), str(item["product_id"]))
            label = f"门店 {key[0]} · 商品 {key[1]}"
            labels.append(label)
            self.series_by_label[label] = key
        self.product_combo.configure(values=labels)
        if labels:
            self.product_combo.current(0)
        self.date_combo.configure(values=self.meta["dates"])
        if self.meta["dates"]:
            self.date_combo.current(0)
        self.horizon_var.set(str(self.defaults["planning_horizon_days"]))
        self._apply_defaults()
        self._refresh_context()

    def _apply_defaults(self) -> None:
        self._setting_inventory = True
        self.regular_price_var.set(_number_text(self.defaults["regular_price"], 4))
        self.cost_ratio_var.set(_percent_text(self.defaults["cost_ratio"]))
        self.min_margin_var.set(_percent_text(self.defaults["min_gross_margin_rate"]))
        self.holding_rate_var.set(_percent_text(self.defaults["holding_cost_rate_per_day"]))
        self.horizon_var.set(str(self.defaults["planning_horizon_days"]))
        self._setting_inventory = False
        self.inventory_dirty = False

    def _on_selection_changed(self) -> None:
        self.inventory_dirty = False
        self._refresh_context()

    def _current_base_payload(self) -> dict[str, Any]:
        label = self.product_var.get().strip()
        key = self.series_by_label.get(label)
        if key is None:
            raise ValueError("请选择商品")
        date = self.date_var.get().strip()
        if not date:
            raise ValueError("请选择日期")
        horizon = self._parse_int(self.horizon_var.get(), "计划期天数", 1, 14)
        return {
            "store_id": key[0],
            "product_id": key[1],
            "date": date,
            "planning_horizon_days": horizon,
        }

    def _refresh_context(self) -> None:
        self._clear_error()
        try:
            payload = self._current_base_payload()
            data = self.service.context_info(payload)
        except Exception as exc:  # noqa: BLE001 - 在界面里给出友好提示
            self.context_data = None
            self.context_var.set("—")
            self.forecast_var.set("")
            self._show_error(f"读取上下文失败：{exc}")
            return

        self.context_data = data
        context = data["context"]
        chips = [
            "节假日" if context["holiday_flag"] else "非节假日",
            "有活动" if context["activity_flag"] else "无活动",
            "折扣：" + (
                _multiplier_text(context["historical_discount"])
                if context["historical_discount"] < 1 - 1e-9
                else "原价"
            ),
            f"温度 {_fmt(context['avg_temperature'], 1)}℃",
            f"降水 {_fmt(context['precpt'], 1)}",
            f"湿度 {_fmt(context['avg_humidity'], 0)}%",
            f"风力 {_fmt(context['avg_wind_level'], 1)}",
        ]
        self.context_var.set("  ·  ".join(chips))
        forecast_values = " → ".join(_fmt(value, 2) for value in data["base_forecast"])
        self.forecast_var.set(
            f"原价下未来 {len(data['base_forecast'])} 天预计销量：{forecast_values}"
        )

        if not self.inventory_dirty:
            defaults = data["defaults"]
            self._setting_inventory = True
            self.on_hand_var.set(_number_text(defaults["on_hand"], 2))
            self.remaining_days_var.set(str(int(defaults["remaining_days"])))
            self._setting_inventory = False

    def _parse_float(self, raw: str, label: str) -> float:
        text = raw.strip()
        if not text:
            raise ValueError(f"{label}不能为空")
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"{label}必须是数字") from exc
        if not math.isfinite(value):
            raise ValueError(f"{label}必须是有效数字")
        return value

    def _parse_int(self, raw: str, label: str, minimum: int | None = None, maximum: int | None = None) -> int:
        value = self._parse_float(raw, label)
        if not value.is_integer():
            raise ValueError(f"{label}必须是整数")
        result = int(value)
        if minimum is not None and result < minimum:
            raise ValueError(f"{label}不能小于 {minimum}")
        if maximum is not None and result > maximum:
            raise ValueError(f"{label}不能大于 {maximum}")
        return result

    def calculate(self) -> None:
        self._clear_error()
        try:
            payload = {
                **self._current_base_payload(),
                "regular_price": self._parse_float(self.regular_price_var.get(), "原价"),
                "cost_ratio": self._parse_float(self.cost_ratio_var.get(), "进价占比") / 100,
                "min_gross_margin_rate": self._parse_float(self.min_margin_var.get(), "最低毛利率") / 100,
                "holding_cost_rate_per_day": self._parse_float(self.holding_rate_var.get(), "每日持有成本") / 100,
                "on_hand": self._parse_float(self.on_hand_var.get(), "现有库存"),
                "remaining_days": self._parse_int(
                    self.remaining_days_var.get(), "库存还能卖的天数", 1, 365
                ),
            }
            data = self.service.quote(payload)
        except (ValueError, KeyError, TypeError) as exc:
            self._show_error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("计算定价失败")
            self._show_error(f"计算失败：{exc}")
            return
        self._render_quote(data)

    def _render_quote(self, data: dict[str, Any]) -> None:
        self.result_empty.pack_forget()
        if not self.result_body.winfo_ismapped():
            self.result_body.pack(fill="both", expand=True)

        self.result_time_var.set(
            f"门店 {data['store_id']} · 商品 {data['product_id']} · {data['date']}"
        )
        decision = data["decision"]
        self.price_var.set(f"¥ {_fmt(decision['price'])}")
        self.multiplier_badge.configure(text=_multiplier_text(decision["multiplier"]))

        reason = decision.get("reason")
        if reason == "markdown":
            bg, fg = WARN_BG, WARN_FG
        elif reason == "markup":
            bg, fg = MARKUP_BG, MARKUP_FG
        else:
            bg, fg = ACCENT_SOFT, ACCENT_DARK
        self.reason_badge.configure(
            text=decision.get("reason_label") or reason or "—", bg=bg, fg=fg
        )

        self.expected_demand_var.set(_fmt(decision["expected_demand_today"]))
        self.expected_value_var.set(_fmt(decision["expected_value"]))
        self.min_price_var.set(
            f"¥ {_fmt(data['constraints']['minimum_price'])}"
            f"（{_multiplier_text(data['constraints']['minimum_price_multiplier'])}）"
        )

        candidates = data["candidates"]
        self.candidate_hint_var.set(
            f"共 {data['candidate_count']} 个候选价，按预计价值展示前 {len(candidates)} 个，"
            "高亮为建议方案"
        )
        for row in self.candidate_table.get_children():
            self.candidate_table.delete(row)
        for candidate in candidates:
            selected = bool(candidate.get("is_selected"))
            self.candidate_table.insert(
                "",
                "end",
                values=(
                    _fmt(candidate["price"]),
                    _multiplier_text(candidate["multiplier"]),
                    _fmt(candidate["expected_demand_today"]),
                    _fmt(candidate["expected_value"]),
                    "建议" if selected else "",
                ),
                tags=("selected",) if selected else (),
            )

    def reset_defaults(self) -> None:
        self._clear_error()
        self.horizon_var.set(str(self.defaults["planning_horizon_days"]))
        self._apply_defaults()
        self._refresh_context()

    def show_model_dialog(self) -> None:
        model = self.meta["model"]
        dialog = tk.Toplevel(self)
        dialog.title("设置 · 模型")
        dialog.configure(bg=CARD)
        dialog.transient(self)
        dialog.resizable(False, False)

        frame = tk.Frame(dialog, bg=CARD, padx=22, pady=18)
        frame.pack(fill="both", expand=True)
        tk.Label(frame, text="设置 · 模型", bg=CARD, fg=MUTED, font=(FONT, 9), anchor="w").pack(
            fill="x"
        )
        tk.Label(
            frame,
            text="模型信息",
            bg=CARD,
            fg=INK,
            font=(FONT, 13, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(2, 12))

        chips = tk.Frame(frame, bg=CARD)
        chips.pack(fill="x")
        chip_texts = [
            f"模型 {model.get('model_type') or 'LightGBMRegressor'}",
            f"{model.get('best_iteration') or '—'} 棵树",
            f"测试 MAE {_fmt(model.get('test_mae'), 3)}",
            f"测试 WMAPE {_pct(model.get('test_wmape'), 1)}",
        ]
        for text in chip_texts:
            tk.Label(
                chips,
                text=text,
                bg=ACCENT_SOFT,
                fg=ACCENT_DARK,
                font=(FONT, 9),
                padx=10,
                pady=5,
            ).pack(side="left", padx=(0, 8))

        tk.Button(
            frame,
            text="关闭",
            command=dialog.destroy,
            bg=CARD,
            fg=INK,
            relief="solid",
            bd=1,
            highlightthickness=0,
            font=(FONT, 10),
            padx=14,
            pady=5,
            cursor="hand2",
        ).pack(anchor="e", pady=(16, 0))

        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.update_idletasks()
        width = max(dialog.winfo_reqwidth(), 420)
        height = dialog.winfo_reqheight()
        x = self.winfo_rootx() + (self.winfo_width() - width) // 2
        y = self.winfo_rooty() + (self.winfo_height() - height) // 2
        dialog.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        dialog.grab_set()
        dialog.focus_set()

    # ------------------------------------------------------------------ 错误提示
    def _show_error(self, message: str) -> None:
        self.error_var.set(message)
        self.error_label.grid()

    def _clear_error(self) -> None:
        self.error_var.set("")
        self.error_label.grid_remove()


def run_gui_check() -> dict[str, Any]:
    """创建一次窗口、执行一次定价并立即关闭，返回自检结果（供打包后验证）。"""

    app = PricingApp(PricingService())
    try:
        app.update_idletasks()
        app.update()
        app.calculate()
        app.update_idletasks()
        app.update()
        if app.error_var.get():
            raise RuntimeError(app.error_var.get())
        return {
            "title": app.title(),
            "price": app.price_var.get(),
            "candidate_rows": len(app.candidate_table.get_children()),
        }
    finally:
        app.destroy()


def main() -> int:
    """启动桌面应用；由 run_app.py 调用。"""

    try:
        service = PricingService()
    except Exception as exc:  # noqa: BLE001 - 启动失败给用户提示
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("FreshAI 启动失败", str(exc))
        root.destroy()
        return 1

    app = PricingApp(service)
    app.mainloop()
    return 0
