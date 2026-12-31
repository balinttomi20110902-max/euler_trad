from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from euler_trade.backtest.metrics import compute_metrics, format_metrics
from euler_trade.backtest.stops import compute_atr
from euler_trade.backtest.trade_log import write_trades_csv
from euler_trade.backtest.benchmark import compare_with_buy_and_hold
from euler_trade.backtest.engine import BacktestConfig
from euler_trade.data.loader import load_ohlcv_csv
from euler_trade.emsv.components import compute_emsv_series
from euler_trade.emsv.model import EMSVEngine
from euler_trade.strategy.policy import Action, PolicyConfig, PolicyFilter

TIMESTAMP_CANDIDATES = ("timestamp", "date", "datetime", "time")


def _make_sample_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.01, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    high = close * (1.0 + rng.uniform(0.001, 0.012, size=n))
    low = close * (1.0 - rng.uniform(0.001, 0.012, size=n))
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    volume = rng.integers(500, 5000, size=n).astype(float)
    return pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close, "volume": volume})


def _detect_timestamp_col(csv_path: Path) -> str | None:
    try:
        header = pd.read_csv(csv_path, nrows=0)
    except Exception:
        return None
    cols = {c.strip().lower(): c for c in header.columns}
    for candidate in TIMESTAMP_CANDIDATES:
        if candidate in cols:
            return cols[candidate]
    return None


def _spin_bps(value: float, maximum: float = 200.0) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(0.0, maximum)
    box.setDecimals(2)
    box.setSingleStep(0.5)
    box.setValue(value)
    return box


def _spin_q(value: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(0.0, 1.5)
    box.setDecimals(2)
    box.setSingleStep(0.05)
    box.setValue(value)
    return box


class CandlestickItem(pg.GraphicsObject):
    """Gyertyadiagram (OHLC) PyQtGraph-hoz."""

    def __init__(self, df: pd.DataFrame) -> None:
        super().__init__()
        self.picture = pg.QtGui.QPicture()
        self._build_picture(df)

    def _build_picture(self, df: pd.DataFrame) -> None:
        painter = pg.QtGui.QPainter(self.picture)
        w = 0.35

        opens = df["open"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)

        for i in range(len(df)):
            bull = closes[i] >= opens[i]
            color = pg.mkColor("#26a69a") if bull else pg.mkColor("#ef5350")
            pen = pg.mkPen(color, width=1.1)
            painter.setPen(pen)
            painter.drawLine(pg.QtCore.QPointF(i, lows[i]), pg.QtCore.QPointF(i, highs[i]))

            body_top = max(opens[i], closes[i])
            body_bot = min(opens[i], closes[i])
            height = max(body_top - body_bot, 1e-6)
            painter.setBrush(pg.mkBrush(color))
            painter.drawRect(pg.QtCore.QRectF(i - w, body_bot, w * 2, height))

        painter.end()

    def paint(self, painter, option, widget=None) -> None:
        painter.drawPicture(0, 0, self.picture)

    def boundingRect(self) -> pg.QtCore.QRectF:
        return pg.QtCore.QRectF(self.picture.boundingRect())


class TrackpadViewBox(pg.ViewBox):
    """Egérrel és macOS touchpaddel kényelmesen használható ViewBox."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setMouseMode(pg.ViewBox.PanMode)

    def wheelEvent(self, ev, axis=None) -> None:
        mods = QApplication.keyboardModifiers()
        delta = ev.delta()
        if delta == 0:
            ev.ignore()
            return

        factor = 0.85 if delta > 0 else 1.18
        center = self.mapSceneToView(ev.scenePos())

        if mods & Qt.ShiftModifier:
            # Shift + görgő / touchpad: függőleges (Y) nagyítás
            self.scaleBy((1.0, factor), center=center)
        elif mods & Qt.AltModifier:
            # Option/Alt + görgő: vízszintes (X) nagyítás
            self.scaleBy((factor, 1.0), center=center)
        else:
            # Alapértelmezett: mindkét tengelyen zoom (görgő / pinch-szimuláció)
            self.scaleBy((factor, factor), center=center)
        ev.accept()


def _compute_drawdown_pct(equity: list[float]) -> list[float]:
    peak = equity[0]
    dd = []
    for val in equity:
        if val > peak:
            peak = val
        dd.append(((val - peak) / peak) * 100.0 if peak else 0.0)
    return dd


class EulerMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("EULER TRADE – Research & Backtest")
        self.resize(1220, 820)

        self.current_df: pd.DataFrame = _make_sample_ohlcv()
        self.source_label_text: str = "Synthetic sample (300 bars)"

        root = QWidget()
        layout = QVBoxLayout(root)

        # 1. sor: adat + költség + szűrők
        controls = QHBoxLayout()
        self.load_btn = QPushButton("Load CSV…")
        self.load_btn.clicked.connect(self.load_csv_dialog)

        self.run_btn = QPushButton("Run EMSV vs Buy & Hold")
        self.run_btn.clicked.connect(self.run_simulation)

        self.reset_zoom_btn = QPushButton("Reset View")
        self.reset_zoom_btn.clicked.connect(self.reset_view)

        self.fee_spin = _spin_bps(2.0)
        self.spread_spin = _spin_bps(1.0)
        self.slippage_spin = _spin_bps(1.0)

        self.entry_q_spin = _spin_q(0.35)
        self.exit_q_spin = _spin_q(0.15)

        self.cooldown_spin = QSpinBox()
        self.cooldown_spin.setRange(0, 100)
        self.cooldown_spin.setValue(4)

        controls.addWidget(self.load_btn)
        controls.addWidget(self.run_btn)
        controls.addWidget(self.reset_zoom_btn)
        controls.addWidget(QLabel("Fee:"))
        controls.addWidget(self.fee_spin)
        controls.addWidget(QLabel("Spread:"))
        controls.addWidget(self.spread_spin)
        controls.addWidget(QLabel("Slippage:"))
        controls.addWidget(self.slippage_spin)
        controls.addWidget(QLabel("entry_q:"))
        controls.addWidget(self.entry_q_spin)
        controls.addWidget(QLabel("exit_q:"))
        controls.addWidget(self.exit_q_spin)
        controls.addWidget(QLabel("Cooldown:"))
        controls.addWidget(self.cooldown_spin)
        controls.addStretch(1)
        layout.addLayout(controls)

        # 2. sor: nézetváltók (gyertya / vonal / mutatók / jelzések)
        view_controls = QHBoxLayout()
        self.chart_mode_combo = QComboBox()
        self.chart_mode_combo.addItems(["Equity vs B&H", "Candlestick (OHLC)"])
        self.chart_mode_combo.currentIndexChanged.connect(self.run_simulation)

        self.show_signals_chk = QCheckBox("BUY/SELL jelzések")
        self.show_signals_chk.setChecked(True)
        self.show_signals_chk.stateChanged.connect(self.run_simulation)

        self.show_sma_chk = QCheckBox("SMA 20 / 50")
        self.show_sma_chk.setChecked(True)
        self.show_sma_chk.stateChanged.connect(self.run_simulation)

        view_controls.addWidget(QLabel("Nézet:"))
        view_controls.addWidget(self.chart_mode_combo)
        view_controls.addWidget(self.show_signals_chk)
        view_controls.addWidget(self.show_sma_chk)
        self.allow_short_chk = QCheckBox("Short engedélyezve")
        self.allow_short_chk.setChecked(True)
        self.allow_short_chk.stateChanged.connect(self.run_simulation)
        view_controls.addWidget(self.allow_short_chk)
        self.stop_chk = QCheckBox("Stop-loss (2×ATR) + 1% kockázat")
        self.stop_chk.setChecked(True)
        self.stop_chk.stateChanged.connect(self.run_simulation)
        view_controls.addWidget(self.stop_chk)
        self.save_trades_btn = QPushButton("Kötések mentése (CSV)")
        self.save_trades_btn.clicked.connect(self.save_trades_dialog)
        view_controls.addWidget(self.save_trades_btn)
        view_controls.addWidget(
            QLabel("Tipp: húzás = mozgatás, görgő = zoom, Shift+görgő = Y zoom, Alt+görgő = X zoom")
        )
        view_controls.addStretch(1)
        layout.addLayout(view_controls)

        self.source_label = QLabel(f"Source: {self.source_label_text}")
        layout.addWidget(self.source_label)

        self.summary_label = QLabel("Kattints a futtatásra.")
        layout.addWidget(self.summary_label)

        # Grafikon layout: felső fő panel + alsó drawdown panel
        self.graphics = pg.GraphicsLayoutWidget()
        self.main_plot = self.graphics.addPlot(row=0, col=0, viewBox=TrackpadViewBox())
        self.main_plot.addLegend()
        self.main_plot.showGrid(x=True, y=True, alpha=0.3)

        self.dd_plot = self.graphics.addPlot(row=1, col=0, viewBox=TrackpadViewBox())
        self.dd_plot.setLabel("left", "Drawdown %")
        self.dd_plot.showGrid(x=True, y=True, alpha=0.3)
        self.dd_plot.setXLink(self.main_plot)

        self.q_plot = self.graphics.addPlot(row=2, col=0, viewBox=TrackpadViewBox())
        self.q_plot.setLabel("left", "Q")
        self.q_plot.showGrid(x=True, y=True, alpha=0.3)
        self.q_plot.setXLink(self.main_plot)

        self.graphics.ci.layout.setRowStretchFactor(0, 3)
        self.graphics.ci.layout.setRowStretchFactor(2, 1)
        self.graphics.ci.layout.setRowStretchFactor(1, 1)
        layout.addWidget(self.graphics)

        self.setCentralWidget(root)
        self.run_simulation()

    def reset_view(self) -> None:
        self.main_plot.enableAutoRange()
        self.dd_plot.enableAutoRange()
        self.q_plot.enableAutoRange()

    def load_csv_dialog(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select OHLCV CSV",
            str(Path.home()),
            "CSV files (*.csv);;All files (*)",
        )
        if not file_path:
            return

        path = Path(file_path)
        ts_col = _detect_timestamp_col(path)
        try:
            df = load_ohlcv_csv(path, timestamp_col=ts_col)
        except Exception as exc:
            self.summary_label.setText(f"CSV hiba: {exc}")
            return

        self.current_df = df
        self.source_label_text = f"{path.name} ({len(df)} rows)"
        self.source_label.setText(f"Source: {self.source_label_text}")
        self.run_simulation()

    def save_trades_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Kötések mentése", "kotesek.csv", "CSV (*.csv)")
        if path:
            self.save_trades(path)

    def save_trades(self, path: str) -> None:
        col = next((c for c in ("timestamp", "datetime", "date", "time") if c in self.last_df.columns), None)
        times = None if col is None else self.last_df[col].tolist()
        write_trades_csv(self.last_trades, path, times)

    def run_simulation(self) -> None:
        df = self.current_df
        if len(df) < 15:
            self.summary_label.setText("Túl kevés sor a számításhoz (legalább 15 gyertya kell).")
            return

        entry_q = self.entry_q_spin.value()
        exit_q = min(self.exit_q_spin.value(), entry_q)

        emsv_inputs = compute_emsv_series(df)
        engine = EMSVEngine()
        policy = PolicyFilter(
            PolicyConfig(
                entry_q=entry_q,
                exit_q=exit_q,
                cooldown_bars=self.cooldown_spin.value(),
                allow_short=self.allow_short_chk.isChecked(),
            )
        )
        intents = [
            policy.step(engine.evaluate(item), volatility=item.volatility, liquidity=item.liquidity)
            for item in emsv_inputs
        ]

        config = BacktestConfig(
            fee_bps=self.fee_spin.value(),
            spread_bps=self.spread_spin.value(),
            slippage_bps=self.slippage_spin.value(),
        )
        report = compare_with_buy_and_hold(
            df["close"].tolist(),
            intents,
            replace(config, stop_atr_mult=2.0 if self.stop_chk.isChecked() else None),
            opens=df["open"].tolist(),
            highs=df["high"].tolist(),
            lows=df["low"].tolist(),
            atr=compute_atr(df),
        )

        self.last_trades = report.strategy.trades
        self.last_df = df

        strat_eq = [config.initial_capital] + [p.equity for p in report.strategy.points]
        bh_eq = [config.initial_capital] + [p.equity for p in report.buy_and_hold.points]
        dd_strat = _compute_drawdown_pct(strat_eq)
        dd_bh = _compute_drawdown_pct(bh_eq)
        x = list(range(len(strat_eq)))

        self.main_plot.clear()
        self.dd_plot.clear()

        mode = self.chart_mode_combo.currentText()
        close_series = df["close"].to_numpy(dtype=float)

        if mode == "Candlestick (OHLC)":
            candles = CandlestickItem(df)
            self.main_plot.addItem(candles)
            if self.show_sma_chk.isChecked():
                sma20 = pd.Series(close_series).rolling(20).mean().to_numpy()
                sma50 = pd.Series(close_series).rolling(50).mean().to_numpy()
                self.main_plot.plot(np.arange(len(close_series)), sma20, pen=pg.mkPen(width=1.5, color="#ffca28"), name="SMA 20")
                self.main_plot.plot(np.arange(len(close_series)), sma50, pen=pg.mkPen(width=1.5, color="#42a5f5"), name="SMA 50")
            anchor_y = close_series
        else:
            self.main_plot.plot(x, strat_eq, pen=pg.mkPen(width=2, color="y"), name="EMSV Strategy")
            self.main_plot.plot(x, bh_eq, pen=pg.mkPen(width=2, color="c"), name="Buy & Hold")
            if self.show_sma_chk.isChecked():
                sma20 = pd.Series(strat_eq).rolling(20).mean().to_numpy()
                self.main_plot.plot(x, sma20, pen=pg.mkPen(width=1.2, style=Qt.DashLine, color="#ffa726"), name="Equity SMA 20")
            anchor_y = np.asarray(strat_eq, dtype=float)

        if self.show_signals_chk.isChecked():
            buy_x, buy_y, sell_x, sell_y = [], [], [], []
            prev_action = Action.FLAT
            for i, intent in enumerate(intents[: len(anchor_y)]):
                if intent.action == Action.BUY and prev_action != Action.BUY:
                    buy_x.append(i)
                    buy_y.append(anchor_y[i])
                elif intent.action == Action.SELL and prev_action != Action.SELL:
                    sell_x.append(i)
                    sell_y.append(anchor_y[i])
                prev_action = intent.action

            if buy_x:
                self.main_plot.plot(
                    buy_x, buy_y, pen=None, symbol="t", symbolBrush="#00e676", symbolSize=9, name="BUY"
                )
            if sell_x:
                self.main_plot.plot(
                    sell_x, sell_y, pen=None, symbol="t1", symbolBrush="#ff5252", symbolSize=9, name="SELL"
                )

        self.dd_plot.plot(x, dd_strat, pen=pg.mkPen(width=1.8, color="#ff5252"), fillLevel=0, brush=(255, 82, 82, 55), name="EMSV DD %")
        self.dd_plot.plot(x, dd_bh, pen=pg.mkPen(width=1.2, color="#4dd0e1"), name="B&H DD %")

        q_values = [engine.evaluate(item).q_score for item in emsv_inputs]
        q_arr = np.array([np.nan if q is None else q for q in q_values], dtype=float)
        self.q_plot.clear()
        self.q_plot.plot(np.arange(len(q_arr)), q_arr, pen=pg.mkPen(width=1.4, color="#b39ddb"), connect="finite")
        for level, color in ((entry_q, "#00e676"), (-entry_q, "#ff5252"), (exit_q, "#888888"), (-exit_q, "#888888")):
            self.q_plot.addLine(y=level, pen=pg.mkPen(color, style=Qt.DashLine))

        self.reset_view()

        self.summary_label.setText(
            f"EMSV: {report.strategy.total_return_pct}% (DD {report.strategy.max_drawdown_pct}%) | "
            f"B&H: {report.buy_and_hold.total_return_pct}% (DD {report.buy_and_hold.max_drawdown_pct}%) | "
            f"Excess: {report.excess_return_pct}% | Trades: {report.strategy.trade_count} | "
            f"Costs: {report.strategy.total_costs_paid}"
        )

        col = next((c for c in ("timestamp", "datetime", "date", "time") if c in df.columns), None)
        per_year = 252.0
        if col is not None:
            t = pd.to_datetime(df[col])
            days = (t.iloc[-1] - t.iloc[0]).total_seconds() / 86400
            if days > 0:
                per_year = (len(df) - 1) / (days / 365.25)
        metrics = compute_metrics(strat_eq, report.strategy.trades, per_year)
        self.summary_label.setText(self.summary_label.text() + "\n" + format_metrics(metrics))


def main() -> None:
    app = QApplication(sys.argv)
    win = EulerMainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
