/**
 * Trading Dashboard — Client-side logic.
 *
 * Fetches /api/health (for header) and /api/positions (for the table),
 * renders positions via Tabulator with sorting, filtering, and expandable
 * detail rows.  Auto-refreshes every 30 seconds.
 */

// ── State ──

let table = null;
let allPositions = [];
let liveAlpacaData = {};  // keyed by symbol, from /api/live-alpaca
let currentStatusFilter = 'all';
const REFRESH_INTERVAL_MS = 30_000;

// Absolute API URL with any embedded credentials stripped. When the dashboard
// is opened with credentials embedded in the page URL (a common basic-auth
// bookmark), relative fetch URLs inherit them and the Fetch API rejects the
// request, leaving every tab — including Performance — permanently empty.
function apiUrl(path) {
    const url = new URL(path, location.href);
    url.username = '';
    url.password = '';
    return url.href;
}

// Database tab state
const DB_PAGE_SIZE = 100;
let dbTables = [];
let dbCurrentTable = null;
let dbOffset = 0;
let dbTable = null;
let perfDetailTable = null;

// Performance tab state
let perfChart = null;
let perfLoaded = false;
let perfHasData = false;
const PERF_COLORS = ['#4fc3f7', '#ffb74d', '#81c784', '#e57373', '#ba68c8', '#fff176'];

// Run Activity / run-history state
let runsLoaded = false;
let runsData = [];
let activityPinnedTs = null;   // historical run currently shown, or null = latest
let latestActivity = { summary: {}, backtestCount: 0 };
let lastHealthRunKey = null;   // identity of the last completed run (see fetchHealth)

// Friendly labels + badge classes per strategy registry key.
const STRATEGY_LABELS = {
    'rsi_mean_reversion': { label: 'RSI Mean Rev.', cls: 'badge-strategy-rsi' },
    'rvol_orb': { label: 'RVOL ORB', cls: 'badge-strategy-rvol' },
    'leveraged_flow_portfolio': {
        label: 'Leveraged Flow', cls: 'badge-strategy-rvol' },
    'etf_rotation': { label: 'ETF Rotation', cls: 'badge-strategy-momentum' },
    'momentum_rank': { label: 'Momentum Rank', cls: 'badge-strategy-momentum' },
    'unattributed': { label: 'Unattributed', cls: 'badge-strategy-unattributed' },
};

function strategyInfo(name) {
    if (!name) return null;
    return STRATEGY_LABELS[name] || { label: name, cls: 'badge-strategy-other' };
}

function strategyBadge(name) {
    const info = strategyInfo(name);
    if (!info) return '<span class="badge badge-strategy-other">—</span>';
    return `<span class="badge ${info.cls}">${info.label}</span>`;
}

// ── DOM refs ──

const $ = (sel) => document.querySelector(sel);

const dom = {
    envBadge: $('#env-badge'),
    paperBadge: $('#paper-badge'),
    dbBadge: $('#db-badge'),
    statusDot: $('#status-dot'),
    lastRunStatus: $('#last-run-status'),
    lastRunDuration: $('#last-run-duration'),
    backtestCount: $('#backtest-count'),
    lastRefresh: $('#last-refresh'),
    positionCount: $('#position-count'),
    filterBtns: document.querySelectorAll('.filter-btn'),
    // Database tab
    dbTableSelect: $('#db-table-select'),
    dbRefreshBtn: $('#db-refresh-btn'),
    dbRowCount: $('#db-row-count'),
    dbError: $('#db-error'),
    dbPrevBtn: $('#db-prev-btn'),
    dbNextBtn: $('#db-next-btn'),
    dbPageLabel: $('#db-page-label'),
    // Run Activity tab
    runSessionBtn: $('#run-session-btn'),
    mLines: $('#m-lines'),
    mOpportunities: $('#m-opportunities'),
    mOrders: $('#m-orders'),
    mNew: $('#m-new'),
    mExits: $('#m-exits'),
    ordersTable: $('#orders-table'),
    activityErrors: $('#activity-errors'),
    activitySubheading: $('#activity-subheading'),
    activityScopeLabel: $('#activity-scope-label'),
    activityLatestBtn: $('#activity-latest-btn'),
    runsTable: $('#runs-table'),
    runsError: $('#runs-error'),
};

// ── Helpers ──

function formatCurrency(val) {
    if (val == null || isNaN(val)) return '—';
    return '$' + Number(val).toFixed(2).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

function formatPercent(val) {
    if (val == null || isNaN(val)) return '—';
    return (Number(val) * 100).toFixed(2) + '%';
}

function formatDate(val) {
    if (!val) return '—';
    const d = new Date(val);
    if (isNaN(d.getTime())) return '—';
    return d.toLocaleDateString('en-US', {
        month: 'short', day: 'numeric', year: 'numeric',
    });
}

function formatTime(val) {
    if (!val) return '—';
    const d = new Date(val);
    if (isNaN(d.getTime())) return '—';
    return d.toLocaleTimeString('en-US', {
        hour: '2-digit', minute: '2-digit', second: '2-digit',
    });
}

function pnlClass(val) {
    if (val == null) return '';
    return Number(val) >= 0 ? 'pnl-positive' : 'pnl-negative';
}

function sideBadge(side) {
    const cls = side === 'short' ? 'badge badge-short' : 'badge badge-long';
    return `<span class="${cls}">${side || 'long'}</span>`;
}

function formatPositionCount(rows) {
    const base = rows.length + ' position' + (rows.length !== 1 ? 's' : '');
    // Append per-strategy counts of OPEN positions when more than one
    // strategy is represented.
    const byStrategy = {};
    rows.forEach(function (row) {
        if (row.closed) return;
        const name = row.strategy_name || 'rsi_mean_reversion';
        byStrategy[name] = (byStrategy[name] || 0) + 1;
    });
    const names = Object.keys(byStrategy);
    if (names.length > 1) {
        const parts = names.map(function (name) {
            const info = strategyInfo(name);
            const label = info ? info.label : name;
            return label + ' ' + byStrategy[name];
        });
        return base + ' · ' + parts.join(' · ');
    }
    return base;
}

function closedBadge(closed) {
    const cls = closed ? 'badge badge-closed' : 'badge badge-open';
    const text = closed ? 'CLOSED' : 'OPEN';
    return `<span class="${cls}">${text}</span>`;
}

function orderStatusBadge(status) {
    if (!status) return '<span class="badge badge-order-none">—</span>';
    var cls = 'badge-order-unknown';
    var label = status;
    switch (status.toLowerCase()) {
        case 'working':
        case 'new':
        case 'accepted':
        case 'pending_new':
            cls = 'badge-order-working';
            label = 'WORKING';
            break;
        case 'held':
            cls = 'badge-order-held';
            label = 'HELD';
            break;
        case 'filled':
            cls = 'badge-order-filled';
            label = 'FILLED';
            break;
        case 'cancelled':
        case 'canceled':
            cls = 'badge-order-cancelled';
            label = 'CANCEL';
            break;
        case 'rejected':
            cls = 'badge-order-rejected';
            label = 'REJECT';
            break;
        case 'expired':
            cls = 'badge-order-expired';
            label = 'EXPIRED';
            break;
        case 'partially_filled':
            cls = 'badge-order-partial';
            label = 'PARTIAL';
            break;
    }
    return '<span class="badge ' + cls + '">' + label + '</span>';
}


function unrealizedPnl(row) {
    const entry = row.entry_price;
    // Prefer live Alpaca price; fall back to stored current_price
    const current = row._liveCurrentPrice != null ? row._liveCurrentPrice : row.current_price;
    const qty = row.quantity;
    const side = row.side || 'long';
    if (!entry || !current || !qty) return null;
    // Dollar P&L is the price move times share count. Multiplying the percent
    // move by `current` instead would scale the result by current/entry, which
    // understates a loss (and a gain) whenever price has moved.
    return side === 'short'
        ? (entry - current) * Math.abs(qty)
        : (current - entry) * Math.abs(qty);
}

function unrealizedPnlPct(row) {
    const entry = row.entry_price;
    // Prefer live Alpaca price; fall back to stored current_price
    const current = row._liveCurrentPrice != null ? row._liveCurrentPrice : row.current_price;
    const side = row.side || 'long';
    if (!entry || !current) return null;
    if (side === 'short') {
        return (entry - current) / entry;
    }
    return (current - entry) / entry;
}

// ── Column definitions with superheaders ──
//
// Columns are organized into three column groups:
//   1. Position Record  — fields persisted to CSV / Postgres
//   2. Live (Alpaca)    — real-time market data from the broker
//   3. Unrealized P&L   — computed from the two sources above
//
// Strategy-specific columns (RSI etc.) are only rendered when the loaded
// data actually contains those fields, so new strategies don't show
// meaningless empty columns.

function hasField(key) {
    return allPositions.some(function (row) {
        return row[key] !== undefined && row[key] !== null;
    });
}

// Null = not applicable (portfolio strategies, closed trades): show a dash.
function dashIfNull(cell) {
    var v = cell.getValue();
    return v == null ? '—' : v;
}

function strategyParamColumns() {
    // RSI-specific columns (legacy strategy) — shown only if present in data.
    var cols = [];
    if (hasField('current_rsi')) {
        cols.push({
            title: 'Cur. RSI', field: 'current_rsi',
            sorter: 'number', hozAlign: 'center', width: 80,
            formatter: function (cell) {
                var v = cell.getValue();
                return v != null ? Number(v).toFixed(1) : '—';
            },
        });
    }
    if (hasField('rsi_period')) {
        cols.push({
            title: 'RSI Per', field: 'rsi_period',
            sorter: 'number', hozAlign: 'center', width: 75,
            headerFilter: 'list',
            headerFilterParams: { values: [2, 8, 14, 20, 30] },
            formatter: dashIfNull,
        });
    }
    if (hasField('rsi_lower')) {
        cols.push({ title: 'RSI Low', field: 'rsi_lower', sorter: 'number', hozAlign: 'center', width: 80, formatter: dashIfNull });
    }
    if (hasField('rsi_upper')) {
        cols.push({ title: 'RSI High', field: 'rsi_upper', sorter: 'number', hozAlign: 'center', width: 80, formatter: dashIfNull });
    }
    // Generic params summary column for any strategy (from the params JSONB).
    cols.push({
        title: 'Params', field: 'params',
        sorter: false, hozAlign: 'left', width: 160,
        formatter: function (cell) {
            var v = cell.getValue();
            if (!v) return '—';
            var text = typeof v === 'string' ? v : JSON.stringify(v);
            return '<span title="' + text.replace(/"/g, '&quot;') + '">' + text + '</span>';
        },
    });
    return cols;
}

function groupPositionRecord() {
    return {
        title: '<span class="colgroup-title">Position Record <em>(CSV / DB)</em></span>',
        columns: [
            {
                title: 'Symbol', field: 'symbol',
                sorter: 'string', headerFilter: 'input',
                headerFilterPlaceholder: 'Filter…',
                width: 85,
            },
            {
                title: 'Strategy', field: 'strategy_name',
                formatter: function (cell) { return strategyBadge(cell.getValue()); },
                sorter: 'string', hozAlign: 'center', width: 125,
                headerFilter: 'list',
                headerFilterParams: {
                    values: Object.keys(STRATEGY_LABELS),
                },
                headerFilterEmptyCheck: function (value) { return value === '' || value == null; },
            },
            {
                title: 'Side', field: 'side',
                formatter: function (cell) { return sideBadge(cell.getValue()); },
                sorter: 'string', headerFilter: 'list',
                headerFilterParams: { values: ['long', 'short'] },
                width: 75, hozAlign: 'center',
            },
            {
                title: 'Shares', field: 'quantity',
                sorter: 'number', hozAlign: 'right', width: 80,
                formatter: function (cell) {
                    var v = cell.getValue();
                    if (v == null) return '—';
                    return Math.abs(v).toLocaleString();
                },
            },
            {
                title: 'Entry $', field: 'entry_price',
                sorter: 'number', hozAlign: 'right', width: 100,
                formatter: function (cell) { return formatCurrency(cell.getValue()); },
            },
            {
                title: 'Entry Date', field: 'entry_date',
                sorter: 'string', hozAlign: 'center', width: 105,
                formatter: function (cell) { return formatDate(cell.getValue()); },
            },
            {
                title: 'Alpha', field: 'alpha',
                sorter: 'number', hozAlign: 'right', width: 80,
                formatter: function (cell) {
                    var v = cell.getValue();
                    return v != null ? Number(v).toFixed(4) : '—';
                },
            },
            // Strategy-specific columns (RSI etc.) injected dynamically
            // based on the fields actually present in the loaded data.
            ].concat(strategyParamColumns()).concat([
            {
                title: 'Stop Loss', field: 'stop_loss_price',
                sorter: 'number', hozAlign: 'right', width: 105,
                formatter: function (cell) { return formatCurrency(cell.getValue()); },
            },
            {
                title: 'Take Profit', field: 'take_profit_price',
                sorter: 'number', hozAlign: 'right', width: 105,
                formatter: function (cell) { return formatCurrency(cell.getValue()); },
            },
            {
                title: 'Status', field: 'closed',
                formatter: function (cell) { return closedBadge(cell.getValue()); },
                sorter: 'boolean', hozAlign: 'center', width: 85,
                headerFilter: 'list',
                headerFilterParams: {
                    values: [true, false],
                    trueLabel: 'Closed', falseLabel: 'Open',
                },
            },
            {
                title: 'Exit Date', field: 'exit_date',
                sorter: 'string', hozAlign: 'center', width: 105,
                formatter: function (cell) { return formatDate(cell.getValue()); },
            },
            {
                title: 'Exit $', field: 'exit_price',
                sorter: 'number', hozAlign: 'right', width: 100,
                formatter: function (cell) {
                    var v = cell.getValue();
                    var est = cell.getRow().getData().exit_price_estimated;
                    if (v == null || !est) return formatCurrency(v);
                    return '<span title="Estimated: no confirmed exit fill">~' +
                        formatCurrency(v) + '</span>';
                },
            },
            {
                title: 'Real. Return', field: 'realized_return',
                sorter: 'number', hozAlign: 'right', width: 100,
                formatter: function (cell) {
                    var v = cell.getValue();
                    if (v == null) return '—';
                    return '<span class="' + pnlClass(v) + '">' + formatPercent(v) + '</span>';
                },
            },
            {
                title: 'Exit Reason', field: 'exit_reason',
                headerFilter: 'input', headerFilterPlaceholder: 'Filter…',
                width: 130,
                formatter: function (cell) { return cell.getValue() || '—'; },
            },
        ]),
    };
}

function groupLiveAlpaca() {
    return {
        title: '<span class="colgroup-title colgroup-alpaca">Live <em>(Alpaca API)</em></span>',
        columns: [
            {
                title: 'Current $', field: '_liveCurrentPrice',
                sorter: 'number', hozAlign: 'right', width: 105,
                formatter: function (cell) {
                    var v = cell.getValue();
                    // fall back to stored current_price if live data unavailable
                    if (v == null) {
                        var row = cell.getRow().getData();
                        v = row.current_price;
                    }
                    return formatCurrency(v);
                },
            },
            {
                title: 'SL Status', field: '_slStatus',
                sorter: 'string', hozAlign: 'center', width: 85,
                formatter: function (cell) { return orderStatusBadge(cell.getValue()); },
            },
            {
                title: 'SL Price', field: '_slPrice',
                sorter: 'number', hozAlign: 'right', width: 95,
                formatter: function (cell) { return formatCurrency(cell.getValue()); },
            },
            {
                title: 'TP Status', field: '_tpStatus',
                sorter: 'string', hozAlign: 'center', width: 85,
                formatter: function (cell) { return orderStatusBadge(cell.getValue()); },
            },
            {
                title: 'TP Price', field: '_tpPrice',
                sorter: 'number', hozAlign: 'right', width: 95,
                formatter: function (cell) { return formatCurrency(cell.getValue()); },
            },
        ],
    };
}

function groupUnrealizedPnl() {
    return {
        title: '<span class="colgroup-title colgroup-pnl">Unrealized P&amp;L <em>(computed)</em></span>',
        columns: [
            {
                title: 'P&amp;L $', field: '_unrealizedPnl',
                sorter: 'number', hozAlign: 'right', width: 105,
                formatter: function (cell) {
                    var v = cell.getValue();
                    if (v == null) return '—';
                    return '<span class="' + pnlClass(v) + '">' + formatCurrency(v) + '</span>';
                },
            },
            {
                title: 'P&amp;L %', field: '_unrealizedPnlPct',
                sorter: 'number', hozAlign: 'right', width: 90,
                formatter: function (cell) {
                    var v = cell.getValue();
                    if (v == null) return '—';
                    return '<span class="' + pnlClass(v) + '">' + formatPercent(v) + '</span>';
                },
            },
        ],
    };
}

function buildColumns() {
    return [
        groupPositionRecord(),
        groupLiveAlpaca(),
        groupUnrealizedPnl(),
    ];
}

// ── Build computed columns from raw data ──

function enrichRow(row) {
    row._unrealizedPnl = row.closed ? null : unrealizedPnl(row);
    row._unrealizedPnlPct = row.closed ? null : unrealizedPnlPct(row);
    return row;
}

/**
 * Merge live Alpaca data (from /api/live-alpaca) into each row.
 * Safe to call even when liveAlpacaData is empty — all _live* fields
 * will be null and the column formatters fall back gracefully.
 */
function enrichLiveAlpaca(row) {
    var live = liveAlpacaData[row.symbol];

    // Current price from Alpaca snapshot
    row._liveCurrentPrice = (live && live.current_price != null) ? live.current_price : null;

    // Stop-loss order
    var sl = (live && live.stop_loss_order) ? live.stop_loss_order : null;
    row._slStatus = sl ? sl.status : null;
    row._slPrice  = sl ? sl.stop_price : null;

    // Take-profit order
    var tp = (live && live.take_profit_order) ? live.take_profit_order : null;
    row._tpStatus = tp ? tp.status : null;
    row._tpPrice  = tp ? tp.limit_price : null;

    return row;
}

// ── Tab switching ──

function switchTab(tabName) {
    document.querySelectorAll('.tab-btn').forEach(function (btn) {
        btn.classList.toggle('active', btn.dataset.tab === tabName);
    });
    document.querySelectorAll('.tab-panel').forEach(function (panel) {
        panel.classList.toggle('active', panel.id === 'tab-' + tabName);
    });
    if (tabName === 'database' && dbTables.length === 0) {
        loadDbTables();
    }
    if (tabName === 'performance' && (!perfLoaded || !perfHasData)) {
        fetchStrategyPerformance();
        fetchEvaluation();
    }
    if (tabName === 'activity' && (!runsLoaded || runsData.length === 0)) {
        fetchRuns();
    }
}

// ── Database browser ──

function dbErrorMsg(msg) {
    dom.dbError.textContent = msg || '';
}

async function loadDbTables() {
    dom.dbError.textContent = '';
    try {
        const resp = await fetch(apiUrl('/api/db/tables'));
        if (resp.status === 501) {
            const data = await resp.json();
            dbErrorMsg(data.error || 'Database browsing not supported by this storage backend.');
            return;
        }
        if (!resp.ok) {
            dbErrorMsg('Failed to load tables (' + resp.status + ')');
            return;
        }
        const data = await resp.json();
        dbTables = data.tables || [];
        dom.dbTableSelect.innerHTML = '';
        if (dbTables.length === 0) {
            dbErrorMsg('No browsable tables found.');
            return;
        }
        dbTables.forEach(function (t) {
            const opt = document.createElement('option');
            opt.value = t;
            opt.textContent = t;
            dom.dbTableSelect.appendChild(opt);
        });
        const saved = dbCurrentTable;
        if (saved && dbTables.indexOf(saved) !== -1) {
            dom.dbTableSelect.value = saved;
        } else {
            dbCurrentTable = dbTables[0];
        }
        await loadDbTable(dbCurrentTable, 0);
    } catch (err) {
        console.error('Failed to load DB tables:', err);
        dbErrorMsg('Failed to load tables.');
    }
}

async function loadDbTable(name, offset) {
    dom.dbError.textContent = '';
    try {
        const resp = await fetch(apiUrl(
            '/api/db/table/' + encodeURIComponent(name) +
            '?limit=' + DB_PAGE_SIZE + '&offset=' + offset
        ));
        if (resp.status === 501) {
            const data = await resp.json();
            dbErrorMsg(data.error || 'Database browsing not supported by this storage backend.');
            return;
        }
        if (!resp.ok) {
            const data = await resp.json().catch(function () { return {}; });
            dbErrorMsg(data.error || 'Failed to fetch table (' + resp.status + ')');
            return;
        }
        const data = await resp.json();
        dbCurrentTable = name;
        dbOffset = offset;

        const rows = data.rows || [];
        const total = data.total || 0;
        const cols = data.columns || [];

        dom.dbRowCount.textContent = total + ' row' + (total !== 1 ? 's' : '');
        const pageStart = total === 0 ? 0 : offset + 1;
        const pageEnd = Math.min(offset + rows.length, total);
        dom.dbPageLabel.textContent = rows.length ? (pageStart + '–' + pageEnd + ' of ' + total) : '—';
        dom.dbPrevBtn.disabled = offset <= 0;
        dom.dbNextBtn.disabled = offset + rows.length >= total;

        const columns = cols.map(function (c) { return { title: c, field: c }; });
        if (dbTable) {
            dbTable.setColumns(columns);
            await dbTable.replaceData(rows);
        } else {
            dbTable = new Tabulator('#db-table-container', {
                data: rows,
                columns: columns,
                layout: 'fitDataFill',
                height: 'calc(100vh - 280px)',
                selectable: false,
                columnHeaderVertAlign: 'bottom',
            });
        }
    } catch (err) {
        console.error('Failed to fetch DB table:', err);
        dbErrorMsg('Failed to fetch table.');
    }
}

// ── Performance tab ──

function perfErrorMsg(msg) {
    var el = document.getElementById('perf-error');
    if (el) el.textContent = msg || '';
}

async function fetchStrategyPerformance() {
    perfErrorMsg('');
    try {
        const resp = await fetch(apiUrl('/api/strategy-performance'));
        if (!resp.ok) {
            const data = await resp.json().catch(function () { return {}; });
            perfErrorMsg(data.error || 'Failed to load performance (' + resp.status + ')');
            return;
        }
        const data = await resp.json();
        const strategies = data.strategies || [];
        renderPerformance(strategies);
        perfLoaded = true;
        perfHasData = strategies.length > 0;
    } catch (err) {
        console.error('Failed to fetch /api/strategy-performance:', err);
        perfErrorMsg('Failed to load performance data.');
    }
}

// ── Weekly evaluation panel (live vs expected, recommended weights) ──

const EVAL_STATUS = {
    healthy: { label: 'Healthy', cls: 'ok' },
    watch: { label: 'Watch', cls: 'warn' },
    degraded: { label: 'Degraded', cls: 'err' },
    insufficient_data: { label: 'Not enough data', cls: 'muted' },
};

async function fetchEvaluation() {
    const panel = document.getElementById('eval-panel');
    if (!panel) return;
    try {
        const resp = await fetch(apiUrl('/api/evaluation?weeks=1'));
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || resp.status);
        renderEvaluation(panel, (data.weeks || [])[0]);
    } catch (err) {
        console.error('Failed to fetch /api/evaluation:', err);
        panel.innerHTML = '<div class="empty-msg">Failed to load the weekly evaluation.</div>';
    }
}

function evalPct(value, digits) {
    return value == null ? '—' : (Number(value) * 100).toFixed(digits) + '%';
}

function renderEvaluation(panel, week) {
    setText('eval-week', week ? week.iso_week + ' · ' + week.mode + ' mode' : '');
    if (!week) {
        panel.innerHTML = '<div class="empty-msg">No weekly evaluation yet.</div>';
        return;
    }
    const rows = week.strategies.map(function (s) {
        const status = EVAL_STATUS[s.status] || { label: s.status, cls: 'muted' };
        const info = strategyInfo(s.strategy_name);
        const details = s.details || {};
        const cells = [
            escapeHtml(info ? info.label : s.strategy_name),
            '<span class="status-badge ' + status.cls + '" title="' +
                escapeHtml(s.reason || '') + '">' + escapeHtml(status.label) + '</span>',
            s.n_trades + (s.n_excluded ? ' (+' + s.n_excluded + ' excluded)' : ''),
            evalPct(s.win_rate, 0) + ' / ' + evalPct(s.expected_win_rate, 0),
            evalPct(s.mean_return, 2) + ' / ' + evalPct(s.expected_mean_return, 2),
            details.score == null ? '—' : Number(details.score).toFixed(2),
            evalPct(s.base_weight, 1),
            evalPct(s.recommended_weight, 1),
            evalPct(s.applied_weight, 1),
        ];
        return '<tr><td>' + cells.join('</td><td>') + '</td></tr>';
    });
    const heads = ['Strategy', 'Status', 'Trades', 'Win rate (live / expected)',
        'Avg trade (live / expected)', 'Score (1y Sharpe, shrunk)', 'Base weight', 'Recommended', 'Applied'];
    panel.innerHTML = '<table class="eval-table"><thead><tr><th>' +
        heads.join('</th><th>') + '</th></tr></thead><tbody>' +
        rows.join('') + '</tbody></table>';
}

function renderPerformance(strategies) {
    renderPerfSummaryCards(strategies);
    renderPerfChart(strategies);
    renderPerfDetailTable(strategies);
}

function renderPerfSummaryCards(strategies) {
    var wrap = document.getElementById('perf-summary-cards');
    if (!wrap) return;
    if (!strategies.length) {
        wrap.innerHTML = '<div class="empty-msg">No performance snapshots yet — they are written at the end of each trading session.</div>';
        return;
    }
    var html = '';
    strategies.forEach(function (s, i) {
        var color = PERF_COLORS[i % PERF_COLORS.length];
        var total = (s.realized_pnl || 0) + (s.unrealized_pnl || 0);
        var pct = (s.budget_notional > 0)
            ? (total / s.budget_notional * 100).toFixed(2) + '%' : '—';
        var cls = total >= 0 ? 'pnl-positive' : 'pnl-negative';
        var info = strategyInfo(s.strategy_name);
        html += '<div class="metric perf-card" style="border-top: 3px solid ' + color + '">' +
            '<span class="metric-value ' + cls + '">' + formatCurrency(total) + '</span>' +
            '<span class="metric-label">' + (info ? info.label : s.strategy_name) + ' · ' + pct + '</span>' +
            '<span class="metric-label">' + s.n_days + ' session' + (s.n_days !== 1 ? 's' : '') +
            ' · ' + (s.open_positions || 0) + ' open</span>' +
            '</div>';
    });
    wrap.innerHTML = html;
}

function renderPerfChart(strategies) {
    var canvas = document.getElementById('perf-chart');
    if (!canvas) return;

    // Share one chronological category axis across strategies: build the
    // sorted union of snapshot dates, then align each strategy's values to it
    // (null where a strategy has no snapshot for that date).
    var dateSet = {};
    strategies.forEach(function (s) {
        (s.series || []).forEach(function (p) {
            if (p.date) dateSet[p.date] = true;
        });
    });
    var labels = Object.keys(dateSet).sort();
    var indexByDate = {};
    labels.forEach(function (d, i) { indexByDate[d] = i; });

    var datasets = strategies.map(function (s, i) {
        var color = PERF_COLORS[i % PERF_COLORS.length];
        var values = labels.map(function () { return null; });
        (s.series || []).forEach(function (p) {
            var idx = indexByDate[p.date];
            if (idx !== undefined) values[idx] = Number(p.cumulative_pnl);
        });
        return {
            label: (strategyInfo(s.strategy_name) || {}).label || s.strategy_name,
            data: values,
            borderColor: color,
            backgroundColor: color,
            tension: 0.2,
            pointRadius: 2,
            spanGaps: true,
        };
    });
    if (perfChart) {
        perfChart.data.labels = labels;
        perfChart.data.datasets = datasets;
        perfChart.update();
        return;
    }
    perfChart = new Chart(canvas, {
        type: 'line',
        data: { labels: labels, datasets: datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x: {
                    type: 'category',
                    ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 12 },
                },
                y: { ticks: {
                    callback: function (v) { return '$' + Number(v).toLocaleString(); },
                } },
            },
            plugins: {
                legend: { position: 'bottom' },
                tooltip: {
                    callbacks: {
                        label: function (ctx) {
                            var v = ctx.parsed.y;
                            return ctx.dataset.label + ': ' +
                                (v == null ? '—' : formatCurrency(v));
                        },
                    },
                },
            },
        },
    });
}

function renderPerfDetailTable(strategies) {
    var wrap = document.getElementById('perf-detail-table');
    if (!wrap) return;
    if (!strategies.length) {
        wrap.innerHTML = '';
        return;
    }
    var rows = [];
    strategies.forEach(function (s) {
        s.series.forEach(function (p) {
            rows.push({
                date: p.date,
                strategy: s.strategy_name,
                open_positions: p.open_positions,
                open_market_value: p.open_market_value,
                unrealized_pnl: p.unrealized_pnl,
                realized_pnl: p.realized_pnl,
                cumulative_pnl: p.cumulative_pnl,
            });
        });
    });
    rows.sort(function (a, b) { return a.date < b.date ? 1 : -1; });

    var columns = [
        { title: 'Date', field: 'date', width: 120 },
        { title: 'Strategy', field: 'strategy', width: 180,
            formatter: function (cell) { return strategyBadge(cell.getValue()); } },
        { title: 'Open', field: 'open_positions', width: 80, hozAlign: 'right' },
        { title: 'Market Value', field: 'open_market_value', width: 140,
            hozAlign: 'right', formatter: function (cell) { return formatCurrency(cell.getValue()); } },
        { title: 'Unrealized P&L', field: 'unrealized_pnl', width: 150,
            hozAlign: 'right', cssClass: 'pnl-cell',
            formatter: function (cell) { return formatCurrency(cell.getValue()); } },
        { title: 'Realized P&L', field: 'realized_pnl', width: 150,
            hozAlign: 'right',
            formatter: function (cell) { return formatCurrency(cell.getValue()); } },
        { title: 'Cumulative P&L', field: 'cumulative_pnl', width: 160,
            hozAlign: 'right',
            formatter: function (cell) {
                var v = cell.getValue();
                return '<span class="' + pnlClass(v) + '">' + formatCurrency(v) + '</span>';
            } },
    ];
    if (perfDetailTable) {
        perfDetailTable.setColumns(columns);
        perfDetailTable.replaceData(rows);
    } else {
        perfDetailTable = new Tabulator('#perf-detail-table', {
            data: rows,
            columns: columns,
            layout: 'fitDataFill',
            height: '420px',
            selectable: false,
        });
    }
}

// ── Fetch & render ──

async function fetchHealth() {
    try {
        const resp = await fetch(apiUrl('/health'));
        const data = await resp.json();

        // Environment
        const env = data.environment || 'dev';
        dom.envBadge.textContent = env;
        dom.envBadge.className = 'env-badge env-' + env;

        // Paper trade
        const paper = data.paper_trade !== false;
        dom.paperBadge.textContent = paper ? 'PAPER' : 'LIVE';
        dom.paperBadge.className = paper ? 'paper-badge' : 'paper-badge live';

        // Database: only an explicit false means down (older servers omit it)
        dom.dbBadge.hidden = data.db_connected !== false;

        // Status
        const status = data.last_run_status || 'unknown';
        dom.statusDot.className = 'status-dot ' + status;
        dom.lastRunStatus.textContent = status.replace(/_/g, ' ');

        // Duration
        const dur = data.last_run_duration_seconds;
        if (dur) {
            const mins = Math.floor(dur / 60);
            const secs = Math.round(dur % 60);
            dom.lastRunDuration.textContent = `${mins}m ${secs}s`;
        } else {
            dom.lastRunDuration.textContent = '—';
        }

        // Enabled strategies (from config, via /health)
        const strategies = Array.isArray(data.strategies_enabled) ? data.strategies_enabled : [];
        if (strategies.length) {
            dom.backtestCount.textContent = String(strategies.length);
            dom.backtestCount.title = strategies.join(', ');
        } else {
            dom.backtestCount.textContent = '—';
            dom.backtestCount.title = '';
        }

        // Run Activity summary + orders feed. When the user has pinned a
        // historical run, don't let the periodic health poll overwrite it.
        latestActivity = {
            summary: data.last_run_summary || {},
            backtestCount: data.last_run_backtest_count || 0,
        };
        if (activityPinnedTs === null) {
            renderActivity(latestActivity.summary, latestActivity.backtestCount);
        }

        // A new completed run appears in /health as a fresh summary timestamp.
        // Refresh the run-history list so it shows up without a manual reload
        // (the startup cycle is not a background job, so no job callback fires).
        var runKey = latestActivity.summary.timestamp || null;
        if (runKey && runKey !== lastHealthRunKey) {
            lastHealthRunKey = runKey;
            if (runsLoaded) fetchRuns();
            if (perfLoaded) {
                fetchStrategyPerformance();
                fetchEvaluation();
            }
        }
    } catch (err) {
        console.error('Failed to fetch /health:', err);
    }
}

// ── Run Activity rendering ──

function actionBadge(action) {
    const key = String(action || '').toLowerCase();
    const cls = {
        'buy': 'buy', 'short': 'short', 'oco': 'oco',
        'close': 'close', 'cover': 'cover', 'sell': 'sell',
    }[key] || 'oco';
    return `<span class="badge-action ${cls}">${action || '—'}</span>`;
}

function renderOrdersTable(orders) {
    if (!dom.ordersTable) return;
    if (!orders || !orders.length) {
        var which = (activityPinnedTs !== null) ? 'this run' : 'the last run';
        dom.ordersTable.innerHTML =
            '<div class="empty-msg">No orders recorded for ' + which + '.</div>';
        return;
    }

    var html = '<table><thead><tr>' +
        '<th>Time</th><th>Symbol</th><th>Action</th><th>Shares</th>' +
        '<th>Price</th><th>Type</th><th>Strategy</th>' +
        '</tr></thead><tbody>';

    orders.forEach(function (o) {
        var shares = o.shares != null
            ? Math.abs(Number(o.shares)).toLocaleString() : '—';
        var strategy = strategyInfo(o.strategy);
        html += '<tr>' +
            '<td>' + formatTime(o.timestamp) + '</td>' +
            '<td><strong>' + (o.symbol || '—') + '</strong></td>' +
            '<td>' + actionBadge(o.action) + '</td>' +
            '<td>' + shares + '</td>' +
            '<td>' + formatCurrency(o.price) + '</td>' +
            '<td>' + (o.type || '—') + '</td>' +
            '<td>' + (strategy ? strategy.label : (o.strategy || '—')) + '</td>' +
            '</tr>';
    });

    html += '</tbody></table>';
    dom.ordersTable.innerHTML = html;
}

function renderActivity(summary, backtestCount) {
    // "Backtests run" is the number of backtest results produced by the last
    // cycle; the remaining metrics come straight from the trading summary.
    if (dom.mLines) dom.mLines.textContent = backtestCount ? backtestCount.toLocaleString() : '—';
    if (dom.mOpportunities) dom.mOpportunities.textContent =
        (summary.opportunities_found != null) ? Number(summary.opportunities_found).toLocaleString() : '—';
    if (dom.mOrders) dom.mOrders.textContent =
        (summary.orders_placed != null) ? Number(summary.orders_placed).toLocaleString() : '—';
    if (dom.mNew) dom.mNew.textContent =
        (summary.new_positions != null) ? Number(summary.new_positions).toLocaleString() : '—';
    if (dom.mExits) dom.mExits.textContent =
        (summary.positions_exited != null) ? Number(summary.positions_exited).toLocaleString() : '—';

    // Errors (if the session reported any)
    if (dom.activityErrors) {
        const errs = summary.errors || [];
        dom.activityErrors.textContent = errs.length
            ? ('⚠ ' + errs.length + ' error(s): ' + errs.join('; ')) : '';
    }

    // Heading reflects whether we're showing the latest session or a run
    // selected from the run history, plus how many orders it placed.
    if (dom.activitySubheading) {
        var ordCount = (summary.orders && summary.orders.length) || 0;
        var base = (activityPinnedTs !== null)
            ? 'Orders placed in this run' : 'Orders placed this session';
        dom.activitySubheading.textContent = ordCount
            ? (base + ' (' + ordCount + ')') : base;
    }

    renderOrdersTable(summary.orders);
}

// ── Run history (all historical runs) ──

function runsErrorMsg(msg) {
    var el = dom.runsError;
    if (el) el.textContent = msg || '';
}

function formatRunTimestamp(ts) {
    if (!ts) return '—';
    var m = String(ts).match(/^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/);
    if (!m) return String(ts);
    var d = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]),
                     Number(m[4]), Number(m[5]), Number(m[6]));
    if (isNaN(d.getTime())) return String(ts);
    return d.toLocaleString('en-US', {
        month: 'short', day: 'numeric', year: 'numeric',
        hour: '2-digit', minute: '2-digit',
    });
}

function formatDuration(seconds) {
    if (seconds == null || isNaN(seconds)) return '—';
    var s = Math.max(0, Math.round(Number(seconds)));
    var m = Math.floor(s / 60);
    s = s % 60;
    return m ? (m + 'm ' + s + 's') : (s + 's');
}

function numOrDash(v) {
    return (v == null || isNaN(v)) ? '—' : Number(v).toLocaleString();
}

function runStatusBadge(status) {
    var v = String(status || 'unknown').toLowerCase();
    var cls = { success: 'success', error: 'error', failed: 'error' }[v] || 'muted';
    return '<span class="run-status ' + cls + '">' + escapeHtml(v) + '</span>';
}

function renderRunsTable(runs, selectedTs) {
    if (!dom.runsTable) return;
    if (!runs || !runs.length) {
        dom.runsTable.innerHTML =
            '<div class="empty-msg">No historical runs recorded yet.</div>';
        return;
    }
    var html = '<table><thead><tr>' +
        '<th>Run</th><th>Status</th><th>Backtests</th><th>Buy signals</th>' +
        '<th>Orders</th><th>New</th><th>Exits</th><th>Duration</th>' +
        '</tr></thead><tbody>';
    runs.forEach(function (r) {
        var s = r.summary || {};
        var cls = (r.timestamp === selectedTs)
            ? ' class="run-row selected"' : ' class="run-row"';
        html += '<tr' + cls + ' data-ts="' + escapeHtml(r.timestamp || '') +
            '" tabindex="0">' +
            '<td>' + formatRunTimestamp(r.timestamp) +
                (r.dry_run ? ' <span class="dry-tag">dry</span>' : '') + '</td>' +
            '<td>' + runStatusBadge(r.status) + '</td>' +
            '<td>' + numOrDash(r.backtest_count) + '</td>' +
            '<td>' + numOrDash(s.opportunities_found) + '</td>' +
            '<td>' + numOrDash(s.orders_placed) + '</td>' +
            '<td>' + numOrDash(s.new_positions) + '</td>' +
            '<td>' + numOrDash(s.positions_exited) + '</td>' +
            '<td>' + formatDuration(r.duration) + '</td>' +
            '</tr>';
    });
    html += '</tbody></table>';
    dom.runsTable.innerHTML = html;

    dom.runsTable.querySelectorAll('tr.run-row').forEach(function (row) {
        var ts = row.getAttribute('data-ts');
        row.addEventListener('click', function () { selectRun(ts); });
        row.addEventListener('keydown', function (ev) {
            if (ev.key === 'Enter' || ev.key === ' ') {
                ev.preventDefault();
                selectRun(ts);
            }
        });
    });
}

async function fetchRuns() {
    runsErrorMsg('');
    try {
        var resp = await fetch(apiUrl('/api/runs?limit=200'));
        if (!resp.ok) {
            var d = await resp.json().catch(function () { return {}; });
            runsErrorMsg(d.error || 'Failed to load run history (' + resp.status + ')');
            return;
        }
        var data = await resp.json();
        runsData = data.runs || [];
        runsLoaded = true;
        renderRunsTable(runsData, activityPinnedTs);
    } catch (err) {
        console.error('Failed to fetch /api/runs:', err);
        runsErrorMsg('Failed to load run history.');
    }
}

function updateActivityScope(run) {
    if (dom.activityScopeLabel) {
        dom.activityScopeLabel.textContent = run
            ? ('Viewing run: ' + formatRunTimestamp(run.timestamp))
            : 'Latest run';
    }
    if (dom.activityLatestBtn) {
        dom.activityLatestBtn.hidden = !run;
    }
}

async function selectRun(ts) {
    if (!ts) return;
    runsErrorMsg('');
    try {
        var resp = await fetch(apiUrl('/api/runs/' + encodeURIComponent(ts)));
        if (!resp.ok) {
            var d = await resp.json().catch(function () { return {}; });
            runsErrorMsg(d.error || 'Failed to load run (' + resp.status + ')');
            return;
        }
        var data = await resp.json();
        var run = data.run;
        activityPinnedTs = ts;
        renderActivity(Object.assign({}, run.summary, { orders: run.orders }),
                       run.backtest_count);
        updateActivityScope(run);
        renderRunsTable(runsData, activityPinnedTs);
        // Make sure the freshly-loaded orders are visible even when the run
        // history list is long.
        if (dom.activitySubheading && dom.activitySubheading.scrollIntoView) {
            dom.activitySubheading.scrollIntoView(
                { behavior: 'smooth', block: 'nearest' });
        }
    } catch (err) {
        console.error('Failed to fetch /api/runs/' + ts, err);
        runsErrorMsg('Failed to load run.');
    }
}

function clearRunSelection() {
    activityPinnedTs = null;
    updateActivityScope(null);
    renderActivity(latestActivity.summary, latestActivity.backtestCount);
    renderRunsTable(runsData, activityPinnedTs);
}

async function fetchLiveAlpaca() {
    try {
        const resp = await fetch(apiUrl('/api/live-alpaca'));
        if (!resp.ok) {
            console.error('Live Alpaca fetch failed:', resp.status);
            liveAlpacaData = {};
            return;
        }
        liveAlpacaData = await resp.json();
        if (!liveAlpacaData || typeof liveAlpacaData !== 'object') {
            liveAlpacaData = {};
        }
    } catch (err) {
        console.error('Failed to fetch /api/live-alpaca:', err);
        liveAlpacaData = {};
    }
}

async function fetchPositions() {
    try {
        // 1. Fetch live Alpaca data FIRST (snapshot prices + bracket orders)
        await fetchLiveAlpaca();

        // 2. Fetch position records from storage
        const resp = await fetch(apiUrl('/api/positions'));

        // Always show last-refresh timestamp after attempting fetch
        dom.lastRefresh.textContent = new Date().toLocaleTimeString();

        if (!resp.ok) {
            console.error('Positions fetch failed:', resp.status);
            return;
        }
        const data = await resp.json();

        if (!Array.isArray(data)) {
            console.error('Unexpected positions response:', data);
            return;
        }

        // Store the full dataset so filter buttons can slice it client-side
        allPositions = data.map(enrichRow).map(enrichLiveAlpaca);

        // Recompute unrealized P&L now that live prices are merged
        allPositions.forEach(function (row) {
            row._unrealizedPnl = row.closed ? null : unrealizedPnl(row);
            row._unrealizedPnlPct = row.closed ? null : unrealizedPnlPct(row);
        });

        // Apply the current filter
        var filtered = allPositions;
        if (currentStatusFilter === 'open') {
            filtered = allPositions.filter(function (row) { return !row.closed; });
        } else if (currentStatusFilter === 'closed') {
            filtered = allPositions.filter(function (row) { return row.closed; });
        }

        dom.positionCount.textContent = formatPositionCount(filtered);

        if (table) {
            await table.replaceData(filtered);
            // Strategy-specific columns depend on the data — refresh them.
            table.setColumns(buildColumns());
        } else {
            table = new Tabulator('#positions-table', {
                data: filtered,
                columns: buildColumns(),
                layout: 'fitDataFill',
                height: 'calc(100vh - 155px)',
                selectable: false,
                columnHeaderVertAlign: 'bottom',
            });
        }
    } catch (err) {
        console.error('Failed to fetch /api/positions:', err);
        dom.lastRefresh.textContent = new Date().toLocaleTimeString();
    }
}

// ── Filter buttons ──

dom.filterBtns.forEach((btn) => {
    btn.addEventListener('click', function () {
        dom.filterBtns.forEach((b) => b.classList.remove('active'));
        this.classList.add('active');
        currentStatusFilter = this.dataset.status;

        // Filter client-side — no re-fetch needed
        var filtered = allPositions;
        if (currentStatusFilter === 'open') {
            filtered = allPositions.filter(function (row) { return !row.closed; });
        } else if (currentStatusFilter === 'closed') {
            filtered = allPositions.filter(function (row) { return row.closed; });
        }
        dom.positionCount.textContent = formatPositionCount(filtered);
        if (table) {
            // Re-enrich live data in case it changed between fetches
            filtered.forEach(enrichLiveAlpaca);
            table.replaceData(filtered);
        }
    });
});

// ── Tab events ──

document.querySelectorAll('.tab-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
        switchTab(this.dataset.tab);
    });
});

var runsRefreshBtn = document.getElementById('runs-refresh-btn');
if (runsRefreshBtn) runsRefreshBtn.addEventListener('click', fetchRuns);
var activityLatestBtn = document.getElementById('activity-latest-btn');
if (activityLatestBtn) activityLatestBtn.addEventListener('click', clearRunSelection);

dom.dbTableSelect.addEventListener('change', function () {
    dbOffset = 0;
    loadDbTable(this.value, 0);
});
dom.dbRefreshBtn.addEventListener('click', function () {
    if (dbCurrentTable) loadDbTable(dbCurrentTable, dbOffset);
});
dom.dbPrevBtn.addEventListener('click', function () {
    if (dbCurrentTable) loadDbTable(dbCurrentTable, Math.max(0, dbOffset - DB_PAGE_SIZE));
});
dom.dbNextBtn.addEventListener('click', function () {
    if (dbCurrentTable) loadDbTable(dbCurrentTable, dbOffset + DB_PAGE_SIZE);
});

// ── Init ──

async function init() {
    await fetchHealth();
    await fetchPositions();
    await fetchJobs();

    // Auto-refresh positions (includes live Alpaca data internally)
    setInterval(fetchPositions, REFRESH_INTERVAL_MS);
    // Refresh header less frequently
    setInterval(fetchHealth, REFRESH_INTERVAL_MS * 2);
    // Poll background jobs (fast while a job is active, slow when idle)
    scheduleJobsPolling();
}

// ── Background jobs (Phase 4) ──

var _jobsPollTimer = null;

function scheduleJobsPolling() {
    // 2s while a job is active, 15s when idle.
    fetchJobs().then(function (hasActive) {
        if (_jobsPollTimer) clearTimeout(_jobsPollTimer);
        _jobsPollTimer = setTimeout(scheduleJobsPolling, hasActive ? 2000 : 15000);
    }).catch(function () {
        if (_jobsPollTimer) clearTimeout(_jobsPollTimer);
        _jobsPollTimer = setTimeout(scheduleJobsPolling, 15000);
    });
}

async function fetchJobs() {
    var resp = await fetch(apiUrl('/api/jobs'));
    if (!resp.ok) return false;
    var data = await resp.json();
    renderJobs(data.jobs || []);
    return data.jobs && data.jobs.length > 0 && data.jobs[0].status === 'running'
        || data.jobs && data.jobs.length > 0 && data.jobs[0].status === 'queued';
}

function renderJobs(jobs) {
    // Active/queued job card (newest first)
    var card = document.getElementById('active-job-card');
    var active = jobs.find(function (j) {
        return j.status === 'running' || j.status === 'queued';
    });
    if (card) {
        if (active) {
            card.hidden = false;
            setText('job-kind', active.kind || 'cycle');
            setText('job-status', active.status);
            setText('job-message', active.message || '—');
            setText('job-pct', (active.progress || 0) + '%');
            var bar = document.getElementById('job-progress-bar');
            if (bar) bar.style.width = (active.progress || 0) + '%';
        } else {
            card.hidden = true;
        }
    }

    var rows = jobs.map(function (j) {
        var started = j.started_at ? new Date(j.started_at * 1000) : null;
        var finished = j.finished_at ? new Date(j.finished_at * 1000) : null;
        var duration = (started && finished)
            ? Math.round((finished - started) / 1000) + 's' : '—';
        return {
            job_id: j.job_id,
            kind: j.kind,
            status: j.status,
            progress: (j.progress || 0) + '%',
            message: j.message || '',
            started: started ? started.toLocaleTimeString() : '—',
            duration: duration,
            error: j.error || ''
        };
    });
    renderJobsTable(rows);
}

var jobsTable = null;

function renderJobsTable(rows) {
    var el = document.getElementById('jobs-table');
    if (!el) return;
    if (jobsTable) {
        jobsTable.replaceData(rows);
        return;
    }
    jobsTable = new Tabulator(el, {
        data: rows,
        layout: 'fitColumns',
        index: 'job_id',
        columns: [
            { title: 'Job', field: 'job_id', width: 120 },
            { title: 'Kind', field: 'kind', width: 110 },
            { title: 'Status', field: 'status', width: 100,
              formatter: function (cell) {
                  var v = cell.getValue();
                  var cls = { done: 'ok', failed: 'err', running: 'warn', queued: 'muted' }[v] || '';
                  return '<span class="status-badge ' + cls + '">' + v + '</span>';
              } },
            { title: 'Progress', field: 'progress', width: 90 },
            { title: 'Message', field: 'message', sorter: false },
            { title: 'Started', field: 'started', width: 110 },
            { title: 'Duration', field: 'duration', width: 100 },
            { title: 'Error', field: 'error', sorter: false,
              formatter: function (cell) {
                  var v = cell.getValue();
                  return v ? '<span class="err-text">' + escapeHtml(v) + '</span>' : '';
              } }
        ]
    });
}

function escapeHtml(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
        return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c] || c;
    });
}

function setText(id, value) {
    var el = document.getElementById(id);
    if (el) el.textContent = value;
}

// Poll a single job until it finishes, updating the Jobs panel live.
function watchJob(jobId, onDone) {
    var poll = async function () {
        var resp = await fetch(apiUrl('/api/jobs/' + encodeURIComponent(jobId)));
        if (resp.ok) {
            var job = await resp.json();
            renderJobs([job]);
            if (job.status === 'done' || job.status === 'failed') {
                if (onDone) onDone(job);
                // A finished cycle may have produced a new run — refresh the
                // Run Activity history so it shows up without a manual reload.
                if (runsLoaded) setTimeout(fetchRuns, 500);
                setTimeout(fetchJobs, 300);
                return;
            }
        }
        setTimeout(poll, 2000);
    };
    poll();
}

// ── Run Now button ──

function setupRunNowButton() {
    var btn = $('#run-now-btn');
    if (!btn) return;

    btn.disabled = false;
    btn.addEventListener('click', async function () {
        if (btn.disabled) return;
        btn.disabled = true;
        btn.textContent = '⏳ Running...';

        try {
            var resp = await fetch(apiUrl('/api/run-cycle'), { method: 'POST' });
            var data = await resp.json();
            if (resp.ok && data.job_id) {
                btn.textContent = '⏳ Queued';
                watchJob(data.job_id, function () {
                    btn.textContent = '▶ Run Now';
                    btn.disabled = false;
                });
            } else if (resp.status === 409) {
                // Already running
                btn.textContent = '⏳ Already running';
                setTimeout(function () {
                    btn.textContent = '▶ Run Now';
                    btn.disabled = false;
                }, 5000);
            } else {
                btn.textContent = '❌ Error';
                console.error('Run cycle failed:', data);
                setTimeout(function () {
                    btn.textContent = '▶ Run Now';
                    btn.disabled = false;
                }, 3000);
            }
        } catch (err) {
            console.error('Run cycle request failed:', err);
            btn.textContent = '❌ Error';
            setTimeout(function () {
                btn.textContent = '▶ Run Now';
                btn.disabled = false;
            }, 3000);
        }
    });
}

// ── Run Session button (reuse latest backtest data) ──

function setupRunSessionButton() {
    var btn = dom.runSessionBtn;
    if (!btn) return;

    btn.disabled = false;
    btn.addEventListener('click', async function () {
        if (btn.disabled) return;
        btn.disabled = true;
        btn.textContent = '⏳ Running...';

        try {
            var resp = await fetch(apiUrl('/api/run-session'), { method: 'POST' });
            var data = await resp.json();
            if (resp.ok && data.job_id) {
                btn.textContent = '⏳ Queued';
                watchJob(data.job_id, function () {
                    btn.textContent = '⚡ Run Session';
                    btn.disabled = false;
                });
            } else if (resp.status === 409) {
                // Already running
                btn.textContent = '⏳ Already running';
                setTimeout(function () {
                    btn.textContent = '⚡ Run Session';
                    btn.disabled = false;
                }, 5000);
            } else {
                btn.textContent = '❌ Error';
                console.error('Run session failed:', data);
                setTimeout(function () {
                    btn.textContent = '⚡ Run Session';
                    btn.disabled = false;
                }, 3000);
            }
        } catch (err) {
            console.error('Run session request failed:', err);
            btn.textContent = '❌ Error';
            setTimeout(function () {
                btn.textContent = '⚡ Run Session';
                btn.disabled = false;
            }, 3000);
        }
    });
}

document.addEventListener('DOMContentLoaded', function () {
    init();
    setupRunNowButton();
    setupRunSessionButton();
});
