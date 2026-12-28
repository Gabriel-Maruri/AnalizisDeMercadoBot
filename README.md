# Bot-de-an-lisis-de-mercado-a-mediano-y-largo-plazo.

Bot cuantitativo de **inversión y acumulación a mediano y largo plazo** (`1D` y `1W`) en Python 3.11+ conectado a **Interactive Brokers** (`ib_async` vía IB Gateway), con control estricto de riesgo entre **1% y 5%** por posición y por riesgo agregado de cartera.

---

## Arquitectura y Flujo de Datos

```mermaid
flowchart LR
    IB["IB Gateway (127.0.0.1:4002/4001)"] -->|reqHistoricalDataAsync| D1["IBKRClient + SQLiteCache"]
    D1 -->|OHLCV 1D/1W| A["MathFeatureEngine (<= t)"]
    A -->|MathSnapshot| B["HybridRegimeEngine"]
    B -->|StrategySignal| C["RiskGuardian (Veto Absoluto)"]
    C -->|RiskDecision / RetentionAdjustment| D2["IBKROrderRouter"]
    D2 -->|Bracket BUY + GTC STP| IB
    D1 --> WF["WalkForwardValidator (Gate 2)"]
```

### Módulos y Fronteras de Responsabilidad
- `config/settings.py` & `src/contracts/schemas.py`: Configuración centralizada (`BotSettings`, prefijo `BOT_`) y contratos tipados Pydantic v2.
- `src/math_engine/features.py`: Indicadores vectorizados `numpy`/`pandas` estrictamente causales (`<= t`) sobre `1D` y `1W` alineados con `pd.merge_asof(..., direction="backward")`: retornos logarítmicos, `EMA_12`, `EMA_26`, velocidad (`v_t`), aceleración (`a_t`), `ATR_14`, `ADX_14`, `RSI_14`, `Parabolic SAR`, volumen relativo y `Z-score` de 50 periodos.
- `src/regime_strategy/hybrid_engine.py`: Máquina de estados multi-temporal (*Tendencia Alcista Estructural*, *Corrección en Tendencia*, *Mercado Bajista / Caos*), bloqueo por 3 semanas consecutivas con aceleración negativa y sin *Take-Profit* fijo cercano.
- `src/risk_manager/position_sizer.py`: Autoridad independiente con poder de veto. Calcula `d_stop = ATR_MULTIPLIER * ATR_14`, cuarto de Kelly, riesgo escalado por `confidence_score` entre `MIN_RISK_PCT` (1%) y `TARGET_RISK_PCT` (acotado por `<= 5%` y cuarto de Kelly), redondeo entero estricto `Q = math.floor(...)`, *breakeven* (`> 2 * d_stop`), *Trailing Stop* semanal (`ATR_14_1W`) y *kill-switch* de cartera (`<= 5%` riesgo agregado y `MAX_DAILY_DRAWDOWN`).
- `src/data_ingestion/ibkr_client.py`: Cliente asíncrono `ib_async` para IB Gateway (`127.0.0.1:4002` paper / `4001` live), `qualifyContractsAsync`, caché SQLite incremental en modo WAL, limitador de pacing (`<= 60` req / `10 min`) y reconexión automática en `disconnectedEvent`.
- `src/execution_engine/order_router.py`: Envío de órdenes *bracket* enteras (`BUY` padre + `StopOrder` `GTC` hijo) bloqueadas si no existe `RiskDecision.approved`.
- `src/backtest_validator/walk_forward.py`: Validador *walk-forward* fuera de muestra (`>= 5` años) con comisiones IBKR reales, *slippage* y *GT-Score*.
- `src/main.py`: Orquestador CLI con salvaguarda `--confirm-live` para cuenta real.

---

## Instalación Local

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

## Conexión con Interactive Brokers (IB Gateway / TWS)

Este bot **no almacena tu usuario ni contraseña de IBKR**. La autenticación se realiza en la aplicación local de **IB Gateway** (o **TWS**):

1. Inicia sesión en **IB Gateway** en modo *Paper Trading*.
2. Ve a **Configure -> Settings -> API -> Settings**:
   - Activa **Enable ActiveX and Socket Clients**.
   - **Socket port**: `4002` para Paper Trading (`4001` para Live) en IB Gateway *(en TWS: `7497` / `7496`, configurable vía `.env`)*.
   - Desmarca **Read-Only API** únicamente cuando quieras ejecutar órdenes con `--execute`.
   - En **Trusted IPs**, agrega `127.0.0.1` y marca **Allow connections from localhost only**.

## Pruebas (Gate 1 y Gate 2)

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Ejecución del Bot

```powershell
# 1. Evaluación en modo seguro (dry-run, puerto 4002 Paper Trading, sin enviar órdenes)
.\.venv\Scripts\python.exe -m src.main SPY AAPL --capital 100000

# 2. Ejecución enviando órdenes bracket en Paper Trading (puerto 4002)
.\.venv\Scripts\python.exe -m src.main SPY --capital 100000 --execute

# 3. Producción Real (puerto 4001) — requiere confirmación explícita --confirm-live
.\.venv\Scripts\python.exe -m src.main SPY --capital 100000 --live --execute --confirm-live
```

## Seguridad, Privacidad y Licencia

- `.gitignore` excluye `.env`, `data/`, `logs/`, `*.sqlite*`, claves (`*.key`, `*.pem`) y `.venv/`.
- Proyecto bajo licencia MIT (ver [LICENSE](LICENSE)).
