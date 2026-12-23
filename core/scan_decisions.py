"""Record the checks applied to a symbol during a single scan."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

Stage = Literal["data_quality", "liquidity", "regime", "scoring", "portfolio"]
Outcome = Literal["selected", "excluded", "watchlist", "unavailable"]
STAGES: tuple[Stage, ...] = ("data_quality", "liquidity", "regime", "scoring", "portfolio")


class Decision(TypedDict):
    ticker: str
    outcome: Outcome
    stage: Stage | None
    code: str
    reason: str


class GateCount(TypedDict):
    checked: int
    passed: int
    bypassed: int


class ScanDecisionReport(TypedDict):
    universe: int
    stages: dict[Stage, GateCount]
    symbols: list[Decision]


def symbol_key(ticker: str) -> str:
    return ticker.upper().removesuffix(".NS")


@dataclass
class SymbolTrace:
    ticker: str
    gates: dict[Stage, str] = field(default_factory=dict)
    decision: Decision | None = None

    def finish(self, stage: Stage, code: str, reason: str, outcome: Outcome) -> None:
        status = {"selected": "passed", "watchlist": "watchlist", "excluded": "blocked", "unavailable": "unknown"}
        self.gates[stage] = status[outcome]
        self.decision = {
            "ticker": self.ticker, "outcome": outcome, "stage": stage, "code": code, "reason": reason,
        }


def record_gate(trace: SymbolTrace | None, stage: Stage, status: str = "passed") -> None:
    if trace is not None:
        trace.gates[stage] = status


def exclude(trace: SymbolTrace | None, stage: Stage, code: str, reason: str) -> None:
    if trace is not None and trace.decision is None:
        trace.finish(stage, code, reason, "excluded")


class ScanTrace:
    def __init__(self, tickers: list[str]) -> None:
        self.symbols = {symbol_key(ticker): SymbolTrace(symbol_key(ticker)) for ticker in tickers}

    def for_symbol(self, ticker: str) -> SymbolTrace | None:
        return self.symbols.get(symbol_key(ticker))

    def report(self) -> ScanDecisionReport:
        stages: dict[Stage, GateCount] = {stage: {"checked": 0, "passed": 0, "bypassed": 0} for stage in STAGES}
        symbols: list[Decision] = []
        for ticker, trace in sorted(self.symbols.items()):
            for stage, status in trace.gates.items():
                stages[stage]["checked"] += int(status in ("passed", "blocked", "watchlist"))
                stages[stage]["passed"] += int(status == "passed")
                stages[stage]["bypassed"] += int(status == "bypassed")
            symbols.append(trace.decision or {
                "ticker": ticker, "outcome": "unavailable", "stage": None,
                "code": "UNREPORTED", "reason": "The scan did not report a decision for this symbol.",
            })
        return {"universe": len(symbols), "stages": stages, "symbols": symbols}


def read_decision_report(value: Any) -> ScanDecisionReport | None:
    if not isinstance(value, dict):
        return None
    universe, stages, symbols = value.get("universe"), value.get("stages"), value.get("symbols")
    if not isinstance(universe, int) or not isinstance(stages, dict) or not isinstance(symbols, list):
        return None
    if any(not isinstance(stages.get(stage), dict)
           or not all(isinstance(stages[stage].get(key), int) for key in ("passed", "checked", "bypassed"))
           for stage in STAGES):
        return None
    if not all(isinstance(row, dict) and isinstance(row.get("ticker"), str)
               and isinstance(row.get("reason"), str) and row.get("outcome") in
               ("selected", "excluded", "watchlist", "unavailable") for row in symbols):
        return None
    return {"universe": universe, "stages": stages, "symbols": symbols}
