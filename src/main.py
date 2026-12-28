from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Optional

from config.settings import BotSettings
from config.settings import settings as default_settings
from src.backtest_validator.walk_forward import WalkForwardReport, WalkForwardValidator
from src.contracts.schemas import (
    OpenPosition,
    OrderExecutionResult,
    PortfolioState,
    RiskDecision,
    SignalAction,
)
from src.data_ingestion.ibkr_client import IBKRClient
from src.execution_engine.order_router import IBKROrderRouter
from src.math_engine.features import MathFeatureEngine
from src.regime_strategy.hybrid_engine import HybridRegimeEngine
from src.risk_manager.position_sizer import RiskGuardian

logger = logging.getLogger(__name__)


class AccumulationBotOrchestrator:
    """End-to-end 1D/1W quantitative accumulation pipeline gated by Gate 2 and RiskGuardian."""

    def __init__(
        self,
        settings: BotSettings = default_settings,
        client: Optional[IBKRClient] = None,
        math_engine: Optional[MathFeatureEngine] = None,
        strategy_engine: Optional[HybridRegimeEngine] = None,
        risk_guardian: Optional[RiskGuardian] = None,
        validator: Optional[WalkForwardValidator] = None,
    ) -> None:
        self.settings = settings
        self.client = client or IBKRClient(settings=settings)
        self.math_engine = math_engine or MathFeatureEngine(settings=settings)
        self.strategy_engine = strategy_engine or HybridRegimeEngine(settings=settings)
        self.risk_guardian = risk_guardian or RiskGuardian(settings=settings)
        self.validator = validator or WalkForwardValidator(settings=settings)
        self.router = IBKROrderRouter(ib=self.client.ib, settings=settings)

    async def process_symbol(
        self,
        symbol: str,
        portfolio: PortfolioState,
        open_position: Optional[OpenPosition] = None,
        active_stop_order_id: Optional[int] = None,
        require_gate2: bool = True,
        execute_orders: bool = False,
    ) -> dict[str, object]:
        """Run data ingestion -> Gate 2 check -> math -> strategy -> risk -> optional order routing."""
        contract_info = await self.client.qualify_stock(symbol)
        df_1d = await self.client.fetch_historical_bars(contract_info, "1D", lookback_years=6)
        df_1w = await self.client.fetch_historical_bars(contract_info, "1W", lookback_years=6)

        gate2_report: Optional[WalkForwardReport] = None
        if require_gate2:
            gate2_report = self.validator.run_walk_forward(
                symbol=symbol,
                df_1d=df_1d,
                df_1w=df_1w,
                initial_capital=portfolio.total_capital,
            )
            if not gate2_report.gate2_passed:
                logger.warning(
                    "Gate 2 walk-forward check failed for %s: %s",
                    symbol,
                    gate2_report.gate2_failures,
                )
                return {
                    "symbol": symbol,
                    "gate2_report": gate2_report,
                    "snapshot": None,
                    "signal": None,
                    "risk_decision": None,
                    "entry_execution": None,
                    "retention_execution": None,
                }

        effective_portfolio = portfolio
        if gate2_report is not None and gate2_report.oos_total_trades >= 5 and gate2_report.oos_reward_risk_ratio > 0.0:
            effective_portfolio = portfolio.model_copy(
                update={
                    "win_rate": min(max(gate2_report.oos_win_rate, 0.01), 0.99),
                    "reward_risk_ratio": gate2_report.oos_reward_risk_ratio,
                }
            )

        snapshot = self.math_engine.latest_snapshot(symbol, df_1d=df_1d, df_1w=df_1w)
        signal = self.strategy_engine.evaluate(snapshot)

        retention_execution: Optional[OrderExecutionResult] = None
        if open_position is not None:
            adjustment = self.risk_guardian.manage_retention(
                position=open_position,
                current_price=snapshot.close_1d,
                atr_14_1w=snapshot.atr_14_1w,
            )
            if adjustment is not None and execute_orders and active_stop_order_id is not None:
                retention_execution = self.router.update_stop_loss(
                    contract_info=contract_info,
                    stop_order_id=active_stop_order_id,
                    quantity=open_position.quantity,
                    adjustment=adjustment,
                )

        decision: Optional[RiskDecision] = None
        entry_execution: Optional[OrderExecutionResult] = None
        if open_position is None and signal.action == SignalAction.BUY:
            decision = self.risk_guardian.evaluate_entry(signal=signal, portfolio=effective_portfolio)
            if decision.approved and execute_orders:
                entry_execution = self.router.place_entry_bracket(
                    contract_info=contract_info,
                    decision=decision,
                )

        return {
            "symbol": symbol,
            "gate2_report": gate2_report,
            "snapshot": snapshot,
            "signal": signal,
            "risk_decision": decision,
            "entry_execution": entry_execution,
            "retention_execution": retention_execution,
        }


async def _async_main(args: argparse.Namespace) -> None:
    if args.live and args.execute and not args.confirm_live:
        raise SystemExit(
            "ERROR: Executing live orders on port 4001 requires explicit --confirm-live flag."
        )

    mode = "live" if args.live else "paper_trading"
    cfg = BotSettings(TRADING_MODE=mode)
    orchestrator = AccumulationBotOrchestrator(settings=cfg)

    await orchestrator.client.connect()
    try:
        portfolio = PortfolioState(
            total_capital=args.capital,
            available_cash=args.capital,
            open_positions_risk_pct=0.0,
            daily_drawdown_pct=0.0,
            win_rate=args.win_rate,
            reward_risk_ratio=args.reward_risk,
            target_risk_pct=cfg.TARGET_RISK_PCT,
        )
        for sym in args.symbols:
            result = await orchestrator.process_symbol(
                symbol=sym,
                portfolio=portfolio,
                require_gate2=not args.skip_gate2,
                execute_orders=args.execute,
            )
            print(f"[{sym}] signal={result['signal']} decision={result['risk_decision']}")
    finally:
        await orchestrator.client.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1D/1W Quantitative Accumulation Bot (Interactive Brokers + 1%-5% Risk Control)"
    )
    parser.add_argument("symbols", nargs="+", help="Ticker symbols to evaluate (e.g. SPY AAPL MSFT)")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Portfolio capital in USD")
    parser.add_argument("--win-rate", type=float, default=0.50, help="Prior win rate W in (0, 1)")
    parser.add_argument("--reward-risk", type=float, default=2.5, help="Prior reward/risk ratio R > 0")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use IB Gateway live port 4001 (defaults to paper_trading port 4002)",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required explicit confirmation when combining --live with --execute",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Submit approved bracket orders to IBKR (default is dry-run evaluation)",
    )
    parser.add_argument(
        "--skip-gate2",
        action="store_true",
        help="Skip Gate 2 walk-forward check before symbol evaluation",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
