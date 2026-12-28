# Análisis de mercado con un bot.

[![CI](https://github.com/Gabriel-Maruri/AnalizisDeMercadoBot/actions/workflows/ci.yml/badge.svg)](https://github.com/Gabriel-Maruri/AnalizisDeMercadoBot/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Bot cuantitativo de **inversión y acumulación a mediano y largo plazo** (`1D` y `1W`) conectado a **Interactive Brokers** (`ib_async` vía IB Gateway), con causalidad estricta sin *look-ahead bias* y control de riesgo obligatorio entre **1% y 5%**.

---

## Características Clave

| Pilar | Implementación |
|---|---|
| **Horizonte** | Acumulación y retención en velas diarias (`1D`) y semanales (`1W`), sin *Take-Profit* fijo cercano. |
| **Causalidad (`<= t`)** | Indicadores vectorizados y alineación `1W -> 1D` con `pd.merge_asof(..., direction="backward")`. |
| **Control de Riesgo** | `RiskGuardian` independiente con veto absoluto, `d_stop = 3.0 * ATR_14`, cuarto de Kelly, redondeo entero `Q = floor(...)`, techo `5%` por trade y cartera, y *kill-switch*. |
| **Retención** | Desplazamiento automático a *breakeven* (`> 2 * d_stop`) y *Trailing Stop* semanal (`ATR_14_1W`) monotónico. |
| **Validación (Gate 2)** | *Walk-forward* fuera de muestra (`>= 5` años) con comisiones IBKR, *slippage* y *GT-Score*. |
| **Infraestructura IBKR** | Caché incremental en SQLite (WAL), limitador de *pacing* (`<= 60` req / 10 min), `qualifyContractsAsync` y órdenes *bracket* (`BUY` + `StopOrder` `GTC`). |

---

## Arquitectura

```mermaid
flowchart LR
    IB["IB Gateway (127.0.0.1:4002 / 4001)"] -->|reqHistoricalDataAsync| D1["IBKRClient + SQLiteCache"]
    D1 -->|OHLCV 1D/1W| A["MathFeatureEngine (<= t)"]
    A -->|MathSnapshot| B["HybridRegimeEngine"]
    B -->|StrategySignal| C["RiskGuardian (Veto Absoluto)"]
    C -->|RiskDecision / RetentionAdjustment| D2["IBKROrderRouter"]
    D2 -->|Bracket BUY + GTC STP| IB
    D1 --> WF["WalkForwardValidator (Gate 2)"]
```

<details>
<summary>Estructura del repositorio</summary>

```text
├── .github/workflows/ci.yml           # CI automático (pytest en Python 3.11 y 3.12)
├── config/settings.py                 # BotSettings (Pydantic BaseSettings, prefijo BOT_)
├── examples/demo_local.py             # Demo práctica offline sin cuenta IBKR
├── src/
│   ├── contracts/schemas.py           # Contratos tipados Pydantic v2
│   ├── math_engine/features.py        # Indicadores 1D/1W causales (<= t)
│   ├── regime_strategy/hybrid_engine.py # 3 regímenes + bloqueo por agotamiento
│   ├── risk_manager/position_sizer.py # Veto, 1/4 Kelly, Q entero, breakeven y trailing 1W
│   ├── data_ingestion/ibkr_client.py  # ib_async + PacingLimiter + SQLiteCandleCache
│   ├── execution_engine/order_router.py # Órdenes bracket enteras (sin Take-Profit)
│   ├── backtest_validator/walk_forward.py # Validador walk-forward >= 5 años (Gate 2)
│   └── main.py                        # Orquestador CLI
└── tests/                             # Suite pytest (Gate 1 y Gate 2)
```

</details>

---

## Inicio Rápido

### 1. Instalación
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Probar sin cuenta de Interactive Brokers (Demo Offline)
```powershell
.\.venv\Scripts\python.exe examples/demo_local.py
```

### 3. Ejecutar Pruebas (Gate 1 y Gate 2)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Conexión con Interactive Brokers (IB Gateway / TWS)

El bot **no almacena credenciales**. La sesión se autentica directamente en **IB Gateway** (o **TWS**):

1. Inicia **IB Gateway** en modo *Paper Trading*.
2. En **Configure -> Settings -> API -> Settings**:
   - Activa **Enable ActiveX and Socket Clients**.
   - **Socket port**: `4002` (Paper) / `4001` (Live) *(TWS: `7497` / `7496` vía `.env`)*.
   - Desmarca **Read-Only API** solo cuando vayas a enviar órdenes con `--execute`.
   - Agrega `127.0.0.1` en **Trusted IPs** y activa **Allow connections from localhost only**.

### Comandos CLI
```powershell
# Evaluación segura (dry-run, puerto 4002 Paper Trading, sin enviar órdenes)
.\.venv\Scripts\python.exe -m src.main SPY AAPL --capital 100000

# Envío de órdenes bracket en Paper Trading (puerto 4002)
.\.venv\Scripts\python.exe -m src.main SPY --capital 100000 --execute

# Cuenta Real (puerto 4001) — requiere confirmación explícita --confirm-live
.\.venv\Scripts\python.exe -m src.main SPY --capital 100000 --live --execute --confirm-live
```

---

## Seguridad y Licencia

- `.gitignore` excluye `.env`, `data/`, `logs/`, `*.sqlite*`, claves (`*.key`, `*.pem`) y `.venv/`.
- Distribuido bajo licencia MIT ([LICENSE](LICENSE)).
