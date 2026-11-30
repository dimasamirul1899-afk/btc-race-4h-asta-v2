// Volatility-Adaptive Band-Step Scalper with Armed Trailing Take-Profit
// and an End-of-Block Guardrail Oscillator for agent-fun/bars-replay/v1.

import {
  runBars,
  type Bar,
  type BarsState,
  type Batch,
  type Fill,
  type OrderInput,
} from './vendor/makefun-bars.ts';

interface AlphaLot {
  price: number;
  qty: bigint;
  bar: number;
  armed: boolean;
  peak: number;
}

interface MicroLot {
  price: number;
  qty: bigint;
  bar: number;
}

const FAST_EMA_SPAN = 12;
const SLOW_EMA_SPAN = 36;
const VOL_WINDOW = 28;
const ANCHOR_DRIFT = 0.08;

const MIN_BUY_STEP_BPS = 25;
const BUY_VOL_MULT = 5.5;
const MIN_SELL_STEP_BPS = 24;
const SELL_VOL_MULT = 5.0;
const MIN_EDGE_BPS = 6;
const DECAY_BARS = 120;
const DECAY_FRAC = 0.2;
const TRAIL_MIN_BPS = 22;
const TRAIL_VOL_MULT = 4.0;

const BASE_LOT_PCT = 12n;
const STEP_LOT_PCT = 12n;
const MAX_LOT_PCT = 48n;
const MAX_DEPLOY_PCT = 98n;

const BLOCK_BARS = 240;
const TARGET_TRADES_PER_BLOCK = 20;
const RUSH_BARS_PER_TRADE = 4;
const MICRO_NOTIONAL = 100_500_000n;
const MICRO_TP_BPS = 16;
const MICRO_RIP_BPS = 3;
const MAX_SLIPPAGE_BPS = 75;

const closes: number[] = [];
let emaFast: number | null = null;
let emaSlow: number | null = null;
let anchor: number | null = null;
let alphaLots: AlphaLot[] = [];
let microLots: MicroLot[] = [];
let blockStartBar = 0;
let blockTrades = 0;
let lastAlphaBar = -100;
let lastMicroBar = -100;

function foldFills(fills: readonly Fill[], barIdx: number): void {
  for (const f of fills) {
    if (f.status !== 'filled') continue;
    blockTrades++;
    const isMicro = f.client_id.startsWith('m');
    if (f.side === 'buy') {
      if (isMicro) {
        microLots.push({ price: Number(f.price), qty: BigInt(f.qty), bar: barIdx });
      } else {
        alphaLots.push({
          price: Number(f.price),
          qty: BigInt(f.qty),
          bar: barIdx,
          armed: false,
          peak: Number(f.price),
        });
      }
      continue;
    }

    let rem = BigInt(f.qty);
    const primary = isMicro ? microLots : alphaLots;
    const secondary = isMicro ? alphaLots : microLots;
    if (isMicro) {
      primary.sort((a, b) => b.price - a.price);
    }
    while (rem > 0n && primary.length > 0) {
      const top = primary[primary.length - 1]!;
      if (top.qty <= rem) {
        rem -= top.qty;
        primary.pop();
      } else {
        top.qty -= rem;
        rem = 0n;
      }
    }
    while (rem > 0n && secondary.length > 0) {
      const top = secondary[secondary.length - 1]!;
      if (top.qty <= rem) {
        rem -= top.qty;
        secondary.pop();
      } else {
        top.qty -= rem;
        rem = 0n;
      }
    }
  }
}

function realizedVolBps(): number {
  if (closes.length <= 8) return 2.5;
  const vw = Math.min(closes.length - 1, VOL_WINDOW);
  let sq = 0;
  for (let i = closes.length - vw; i < closes.length; i++) {
    const r = ((closes[i]! - closes[i - 1]!) / closes[i - 1]!) * 10_000;
    sq += r * r;
  }
  return Math.max(1.5, Math.sqrt(sq / vw));
}

function roundTripCostBps(amountUnits: number, depthUnits: number): number {
  if (depthUnits <= 0) return 30;
  return 12 + (20_000 * amountUnits) / depthUnits;
}

function mergeDustLots(state: BarsState, symbol: string, minNotional: bigint): void {
  const dustThreshold = minNotional + 5_000_000n;
  while (alphaLots.length >= 2 && state.value(symbol, alphaLots[alphaLots.length - 1]!.qty) < dustThreshold) {
    const dust = alphaLots.pop()!;
    const dst = alphaLots[alphaLots.length - 1]!;
    const totalQty = dst.qty + dust.qty;
    dst.price = (dst.price * Number(dst.qty) + dust.price * Number(dust.qty)) / Number(totalQty);
    dst.qty = totalQty;
    dst.armed = dst.armed && dust.armed;
  }
}

/** Compute dynamic slippage cap from modelled slippage + pool price impact + safety buffer. */
function slippageCapBps(state: BarsState, symbol: string, notional: bigint): number {
  const impact = Number(state.impactBps(symbol, notional) ?? 20n);
  const total = state.hello.fees.slippage_bps + impact + 50;
  if (total < MAX_SLIPPAGE_BPS) return MAX_SLIPPAGE_BPS;
  return total > 150 ? 150 : total;
}

/** Check whether the newest alpha lot has reached its armed trailing take-profit exit. */
function tryAlphaExit(
  state: BarsState,
  symbol: string,
  c: number,
  barIdx: number,
  volBps: number,
  depthUnits: number,
  posQty: bigint,
  posVal: bigint,
  minNotional: bigint,
): OrderInput | null {
  if (alphaLots.length === 0 || posQty <= 0n) return null;
  const top = alphaLots[alphaLots.length - 1]!;
  if (c > top.peak) top.peak = c;
  const gainBps = ((c - top.price) / top.price) * 10_000;
  const lotVal = state.value(symbol, top.qty);
  const costBps = roundTripCostBps(Number(lotVal), depthUnits);
  const decay = Math.min(1, (barIdx - top.bar) / DECAY_BARS);
  const sellStepBps = Math.max(MIN_SELL_STEP_BPS, SELL_VOL_MULT * volBps);
  const tpBps = Math.max(costBps + MIN_EDGE_BPS, sellStepBps * (1 - decay * DECAY_FRAC));
  if (gainBps >= tpBps) top.armed = true;

  const inUptrend = emaFast !== null && c > emaFast;
  const dropFromPeakBps = ((top.peak - c) / top.peak) * 10_000;
  const trailBps = Math.max(TRAIL_MIN_BPS, TRAIL_VOL_MULT * volBps);
  if (!top.armed || (inUptrend && dropFromPeakBps < trailBps && gainBps > costBps + 3)) {
    return null;
  }

  let sellQty = top.qty > posQty ? posQty : top.qty;
  if (posVal - state.value(symbol, sellQty) < minNotional + 10_000_000n && microLots.length === 0) {
    sellQty = posQty;
  }
  const sellVal = state.value(symbol, sellQty);
  if (sellQty > 0n && (sellQty === posQty || sellVal >= minNotional)) {
    anchor = c;
    lastAlphaBar = barIdx;
    return {
      side: 'sell',
      symbol,
      client_id: `a_${barIdx}`,
      qty: sellQty,
      max_slippage_bps: slippageCapBps(state, symbol, sellVal),
    };
  }
  return null;
}

/** Check whether price dipped by the volatility-adaptive step below reference to open an alpha lot. */
function tryAlphaEntry(
  state: BarsState,
  symbol: string,
  c: number,
  barIdx: number,
  volBps: number,
  posVal: bigint,
  maxAllowed: bigint,
  minNotional: bigint,
): OrderInput | null {
  if (anchor === null) return null;
  const refBuy = alphaLots.length > 0 ? alphaLots[alphaLots.length - 1]!.price : anchor;
  const buyStepBps = Math.max(MIN_BUY_STEP_BPS, BUY_VOL_MULT * volBps);
  const pct = BASE_LOT_PCT + BigInt(alphaLots.length) * STEP_LOT_PCT;
  const cappedPct = pct < MAX_LOT_PCT ? pct : MAX_LOT_PCT;
  let spend = (state.equity * cappedPct) / 100n;
  if (posVal + spend > maxAllowed) spend = maxAllowed > posVal ? maxAllowed - posVal : 0n;
  if (state.cash < spend) spend = state.cash;

  if (((refBuy - c) / refBuy) * 10_000 >= buyStepBps && barIdx - lastAlphaBar >= 2 && spend >= minNotional) {
    anchor = c;
    lastAlphaBar = barIdx;
    return {
      side: 'buy',
      symbol,
      client_id: `a_${barIdx}`,
      notional_quote_units: spend,
      max_slippage_bps: slippageCapBps(state, symbol, spend),
    };
  }
  return null;
}

/** Maintain the 20-trades-per-240-bar guardrail using minimal-notional micro-rebalances. */
function tryGuardrailTrade(
  state: BarsState,
  symbol: string,
  c: number,
  prev: number,
  barIdx: number,
  devFastBps: number,
  posQty: bigint,
  posVal: bigint,
  maxAllowed: bigint,
  minNotional: bigint,
): OrderInput | null {
  const inBlock = barIdx - blockStartBar;
  const remBars = BLOCK_BARS - 2 - inBlock;
  const remNeeded = TARGET_TRADES_PER_BLOCK - blockTrades;
  const mustRush = remNeeded > 0 && remBars <= remNeeded * RUSH_BARS_PER_TRADE;
  const gap = mustRush ? 1 : 6;

  if (microLots.length > 0 && posQty > 0n) {
    let best = microLots[0]!;
    for (const lot of microLots) {
      if (lot.price < best.price) best = lot;
    }
    const gainBps = ((c - best.price) / best.price) * 10_000;
    const age = barIdx - best.bar;
    const tpHit = gainBps >= MICRO_TP_BPS;
    const ripSell = remNeeded > 0 && devFastBps >= MICRO_RIP_BPS && gainBps >= 0 && age >= 2;
    const urgentSell = mustRush && (c >= prev || remBars <= remNeeded * 2 + 2);
    if (tpHit || ripSell || urgentSell) {
      let sellQty = best.qty > posQty ? posQty : best.qty;
      if (posVal - state.value(symbol, sellQty) < minNotional + 10_000_000n && alphaLots.length === 0) {
        sellQty = posQty;
      }
      const sellVal = state.value(symbol, sellQty);
      if (sellQty > 0n && (sellQty === posQty || sellVal >= minNotional)) {
        lastMicroBar = barIdx;
        return {
          side: 'sell',
          symbol,
          client_id: `m_${barIdx}`,
          qty: sellQty,
          max_slippage_bps: slippageCapBps(state, symbol, sellVal),
        };
      }
    }
  }

  const microBuySize = MICRO_NOTIONAL > minNotional ? MICRO_NOTIONAL : minNotional + 500_000n;
  const canBuyMicro = state.cash >= microBuySize && posVal + microBuySize <= maxAllowed;
  if (mustRush && !canBuyMicro && posVal >= minNotional * 2n + 15_000_000n && barIdx - lastMicroBar >= gap && inBlock < BLOCK_BARS - 2) {
    const trimQty = ((minNotional + 1_000_000n) * posQty) / posVal;
    const trimVal = state.value(symbol, trimQty);
    if (trimQty > 0n && trimVal >= minNotional && posVal - trimVal >= minNotional + 5_000_000n) {
      lastMicroBar = barIdx;
      return {
        side: 'sell',
        symbol,
        client_id: `a_${barIdx}`,
        qty: trimQty,
        max_slippage_bps: slippageCapBps(state, symbol, trimVal),
      };
    }
  }

  if (mustRush && microLots.length < 1 && barIdx - lastMicroBar >= gap && canBuyMicro && inBlock < BLOCK_BARS - 2) {
    lastMicroBar = barIdx;
    return {
      side: 'buy',
      symbol,
      client_id: `m_${barIdx}`,
      notional_quote_units: microBuySize,
      max_slippage_bps: slippageCapBps(state, symbol, microBuySize),
    };
  }
  return null;
}

function decide(state: BarsState, batch: Batch): OrderInput[] {
  const symbol = state.hello.symbols[0]?.symbol ?? 'CBBTC';
  const barIdx = batch.seq;
  if (barIdx - blockStartBar >= BLOCK_BARS) {
    blockStartBar = barIdx;
    blockTrades = 0;
  }

  foldFills(batch.fills, barIdx);

  const bar: Bar | undefined = batch.bars.find((x) => x.symbol === symbol);
  if (bar === undefined) return [];

  const c = Number(bar.c);
  const prev = closes.length >= 1 ? closes[closes.length - 1]! : c;
  closes.push(c);

  emaFast = emaFast === null ? c : emaFast + (2 / (FAST_EMA_SPAN + 1)) * (c - emaFast);
  emaSlow = emaSlow === null ? c : emaSlow + (2 / (SLOW_EMA_SPAN + 1)) * (c - emaSlow);
  if (anchor === null) anchor = c;

  if (state.warmingUp) return [];

  const held = state.positions.get(symbol);
  const posQty = held?.qty ?? 0n;
  const posVal = state.value(symbol, posQty);
  if (posQty === 0n) {
    alphaLots = [];
    microLots = [];
  }

  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  mergeDustLots(state, symbol, minNotional);

  const volBps = realizedVolBps();
  const depthArr = state.depthAt(symbol);
  const depthUnits = depthArr !== null && depthArr.length > 0 ? Number(depthArr[0]!) : 600_000_000_000;
  const devFastBps = ((c - emaFast) / emaFast) * 10_000;

  if (alphaLots.length === 0) {
    anchor = anchor + ANCHOR_DRIFT * (emaSlow - anchor);
  }

  const maxPos = (state.equity * MAX_DEPLOY_PCT) / 100n;
  const weightRoom = state.weightRoom(symbol);
  const maxAllowed = maxPos < posVal + weightRoom ? maxPos : posVal + weightRoom;

  const alphaExit = tryAlphaExit(state, symbol, c, barIdx, volBps, depthUnits, posQty, posVal, minNotional);
  if (alphaExit !== null) return [alphaExit];

  const alphaEntry = tryAlphaEntry(state, symbol, c, barIdx, volBps, posVal, maxAllowed, minNotional);
  if (alphaEntry !== null) return [alphaEntry];

  const guardrail = tryGuardrailTrade(state, symbol, c, prev, barIdx, devFastBps, posQty, posVal, maxAllowed, minNotional);
  return guardrail !== null ? [guardrail] : [];
}

await runBars({
  onBatch(state, batch) {
    return decide(state, batch);
  },
});
