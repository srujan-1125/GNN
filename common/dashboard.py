"""
common/dashboard.py
Static live-progress dashboard (polls progress/<laptop>/status.json).
"""
from common.config import PROGRESS_DIR


def generate_dashboard_html():
    """Generates standalone local offline dashboard HTML in progress/<laptop_id>/dashboard.html."""
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Laptop A — GNN Imbalance Benchmark</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        header { display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #334155; padding-bottom: 12px; margin-bottom: 20px; }
        h1 { margin: 0; font-size: 24px; color: #38bdf8; }
        .badge { background: #0284c7; color: white; padding: 4px 10px; border-radius: 9999px; font-size: 13px; font-weight: bold; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin-bottom: 24px; }
        .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 16px; }
        .card h3 { margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; color: #94a3b8; letter-spacing: 0.5px; }
        .card .val { font-size: 28px; font-weight: bold; color: #f1f5f9; }
        .progress-bar-container { background: #334155; border-radius: 9999px; height: 16px; overflow: hidden; margin: 8px 0 4px 0; }
        .progress-bar { background: linear-gradient(90deg, #38bdf8, #818cf8); height: 100%; width: 0%; transition: width 0.3s; }
        table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }
        th, td { text-align: left; padding: 8px 12px; border-bottom: 1px solid #334155; }
        th { background: #1e293b; color: #94a3b8; }
        tr:hover { background: #1e293b; }
        .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #22c55e; margin-right: 6px; }
        .status-idle { background: #94a3b8; }
        .footer { text-align: center; margin-top: 30px; font-size: 12px; color: #64748b; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1><span class="status-dot" id="statusDot"></span>Laptop A — GNN Imbalance Benchmark</h1>
                <div style="font-size: 13px; color: #94a3b8; margin-top: 4px;">5 Datasets × 20 GNN Methods × 3 Seeds × 17 Settings (5,100 Runs Total)</div>
            </div>
            <div>
                <span class="badge" id="deviceBadge">CUDA ACTIVE</span>
            </div>
        </header>

        <div class="card" style="margin-bottom: 20px;">
            <h3>Overall Benchmark Completion</h3>
            <div style="display: flex; justify-content: space-between; align-items: baseline;">
                <span class="val" id="percentText">0.0%</span>
                <span style="color: #94a3b8;" id="runsCount">0 / 5,100 Completed</span>
            </div>
            <div class="progress-bar-container">
                <div class="progress-bar" id="progressBar"></div>
            </div>
            <div style="display: flex; justify-content: space-between; font-size: 12px; color: #94a3b8; margin-top: 6px;">
                <span id="elapsedText">Elapsed: 0m</span>
                <span id="etaText">Estimated ETA: Calculating...</span>
            </div>
        </div>

        <div class="grid">
            <div class="card">
                <h3>Active Run</h3>
                <div style="font-size: 18px; font-weight: bold; color: #38bdf8;" id="activeDataset">None</div>
                <div style="font-size: 13px; color: #cbd5e1; margin-top: 4px;" id="activeMethod">-</div>
                <div style="font-size: 12px; color: #94a3b8; margin-top: 4px;" id="activeSetting">-</div>
            </div>
            <div class="card">
                <h3>Validation Metric</h3>
                <div class="val" id="valMetric" style="color: #34d399;">0.00%</div>
                <div style="font-size: 12px; color: #94a3b8; margin-top: 4px;" id="epochText">Epoch 0 / 80</div>
            </div>
            <div class="card">
                <h3>Hardware / VRAM</h3>
                <div class="val" id="vramText" style="color: #f472b6;">0 MB</div>
                <div style="font-size: 12px; color: #94a3b8; margin-top: 4px;" id="deviceInfo">RTX 3050 6GB Laptop GPU</div>
            </div>
            <div class="card">
                <h3>Failures / Retries</h3>
                <div class="val" id="failuresText" style="color: #fb7185;">0</div>
                <div style="font-size: 12px; color: #94a3b8; margin-top: 4px;">Zero unhandled crashes</div>
            </div>
        </div>

        <div class="card">
            <h3>Recent Completed Runs</h3>
            <table>
                <thead>
                    <tr>
                        <th>Timestamp</th>
                        <th>Dataset</th>
                        <th>Block</th>
                        <th>Method</th>
                        <th>Setting</th>
                        <th>Seed</th>
                        <th>Macro-F1</th>
                        <th>Balanced Acc</th>
                        <th>Duration</th>
                        <th>Fingerprint</th>
                    </tr>
                </thead>
                <tbody id="recentRunsBody">
                    <tr><td colspan="10" style="text-align: center; color: #64748b;">No completed runs loaded yet.</td></tr>
                </tbody>
            </table>
        </div>

        <div class="footer">
            Auto-refreshing live from status.json and progress.csv every 3s • Antigravity Autonomous Research Harness
        </div>
    </div>

    <script>
        async function updateDashboard() {
            try {
                const res = await fetch('./status.json?t=' + Date.now());
                if (!res.ok) return;
                const data = await res.json();

                const completed = data.completed_runs || 0;
                const total = data.total_runs || 5100;
                const pct = ((completed / Math.max(total, 1)) * 100).toFixed(1);

                document.getElementById('percentText').innerText = pct + '%';
                document.getElementById('runsCount').innerText = `${completed.toLocaleString()} / ${total.toLocaleString()} Completed`;
                document.getElementById('progressBar').style.width = pct + '%';

                const elapsedMin = Math.round((data.elapsed_seconds || 0) / 60);
                document.getElementById('elapsedText').innerText = `Elapsed: ${elapsedMin}m`;

                if (data.estimated_remaining_seconds) {
                    const etaHours = (data.estimated_remaining_seconds / 3600).toFixed(1);
                    document.getElementById('etaText').innerText = `Estimated ETA: ~${etaHours} hours`;
                }

                document.getElementById('activeDataset').innerText = data.dataset_id ? data.dataset_id.toUpperCase() : 'Idle';
                document.getElementById('activeMethod').innerText = `${data.method_id || ''} - ${data.method_name || ''}`;
                document.getElementById('activeSetting').innerText = `${data.block || ''} | Setting: ${data.setting || 'Default'} | Seed: ${data.seed || 42}`;

                document.getElementById('valMetric').innerText = (data.best_val_f1 || 0).toFixed(2) + '%';
                document.getElementById('epochText').innerText = `Epoch ${data.current_epoch || 0} / 80 (Best Val Macro-F1)`;

                document.getElementById('vramText').innerText = `${Math.round(data.vram_allocated_mb || 0)} MB`;
                document.getElementById('failuresText').innerText = data.failures || 0;

                const statusDot = document.getElementById('statusDot');
                if (data.status === 'RUNNING') {
                    statusDot.className = 'status-dot';
                } else {
                    statusDot.className = 'status-dot status-idle';
                }

                // Fetch recent runs
                const pRes = await fetch('./progress.csv?t=' + Date.now());
                if (pRes.ok) {
                    const text = await pRes.text();
                    const lines = text.trim().split('\\n').slice(1);
                    const recent = lines.slice(-8).reverse();
                    let rowsHtml = '';
                    for (const line of recent) {
                        const parts = line.split(',');
                        if (parts.length >= 10) {
                            rowsHtml += `<tr>
                                <td>${parts[0].split('T')[1]?.substring(0,8) || parts[0]}</td>
                                <td><strong>${parts[3]}</strong></td>
                                <td>${parts[4]}</td>
                                <td>${parts[5]}</td>
                                <td>${parts[6]}</td>
                                <td>${parts[7]}</td>
                                <td style="color:#38bdf8; font-weight:bold;">${parseFloat(parts[8] || 0).toFixed(2)}%</td>
                                <td style="color:#34d399;">${parseFloat(parts[9] || 0).toFixed(2)}%</td>
                                <td>${parseFloat(parts[11] || 0).toFixed(1)}s</td>
                                <td><code>${parts[12] || ''}</code></td>
                            </tr>`;
                        }
                    }
                    if (rowsHtml) {
                        document.getElementById('recentRunsBody').innerHTML = rowsHtml;
                    }
                }
            } catch (e) {
                console.log('Update error:', e);
            }
        }

        setInterval(updateDashboard, 3000);
        updateDashboard();
    </script>
</body>
</html>
"""
    dashboard_path = PROGRESS_DIR / "dashboard.html"
    with open(dashboard_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    return dashboard_path
