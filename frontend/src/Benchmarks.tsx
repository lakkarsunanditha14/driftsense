import { BarList } from './BarList'
import { f3, modelColor, modelName, results } from './results'

const VARIANTS: Record<string, string> = {
  full: 'Full model',
  no_semantic: 'Message IDs instead of meanings',
  no_time_gaps: 'Without time gaps',
  mean_pool: 'Plain average instead of attention',
  focal_loss: 'Focal loss instead of cross-entropy',
  random_split: 'Random split (lets the future leak in)',
}

const TRANSFER: Record<string, string> = {
  transfer_zero_shot: 'HDFS model as is',
  transfer_head: 'HDFS model, head retrained',
  scratch_driftsense: 'DriftSense trained from scratch',
  scratch_lightgbm: 'LightGBM trained from scratch',
}

const seeds = (n: number) => `${n} ${n === 1 ? 'seed' : 'seeds'}`

export function Benchmarks() {
  const e1 = results.e1
  const ds = e1.find((r) => r.model === 'driftsense')!
  const top = e1[0]
  const bglFull = results.e5
    .filter((r) => r.setting === 'full')
    .sort((a, b) => b.pr_auc.mean - a.pr_auc.mean)
  const transfer = ['0%', '1%', '5%'].map((setting) => ({
    setting,
    rows: results.e5
      .filter((r) => r.setting === setting)
      .sort((a, b) => b.pr_auc.mean - a.pr_auc.mean),
  }))
  const e8 = results.e8
  const engines = results.e7.engines
  const sizeKey: Record<string, string> = {
    pytorch_fp32: 'pytorch_fp32',
    onnx_fp32: 'onnx_fp32',
    onnx_int8: 'onnx_int8',
  }
  const engineName: Record<string, string> = {
    pytorch_fp32: 'PyTorch',
    onnx_fp32: 'ONNX',
    onnx_int8: 'ONNX, 8-bit weights',
  }

  return (
    <div className="bench">
      <h1 className="title">Benchmarks</h1>
      <p className="sub">
        Saved results from the experiments in docs/experiments.md, including the ones
        DriftSense loses. Whiskers show ±1 standard deviation over training seeds.
      </p>

      <section className="bench-section">
        <h2>Unchanged HDFS logs</h2>
        <p className="takeaway">
          On logs like the training data, {top.name} has the highest F1 ({f3(top.f1.mean)}).
          DriftSense scores {f3(ds.f1.mean)}, with {(ds.false_alarm_rate * 100).toFixed(2)}% of
          normal sessions flagged.
        </p>
        <BarList
          caption="Test F1 on the HDFS test split"
          bars={e1.map((r) => ({
            key: r.model,
            label: r.name,
            value: r.f1.mean,
            std: r.f1.std,
            color: modelColor(r.model),
            note: seeds(r.seeds),
          }))}
        />
      </section>

      <section className="bench-section">
        <h2>A second system: BGL supercomputer logs</h2>
        <p className="takeaway">
          With all training labels, DriftSense ranks first by PR-AUC ({f3(bglFull[0].pr_auc.mean)}
          ), but every model finds BGL much harder than HDFS.
        </p>
        <BarList
          caption="PR-AUC on the BGL test windows, trained on BGL"
          bars={bglFull.map((r) => ({
            key: r.model,
            label: modelName(r.model),
            value: r.pr_auc.mean,
            std: r.pr_auc.std,
            color: modelColor(r.model),
            note: seeds(r.seeds),
          }))}
        />
        <h3>Reusing the HDFS model on BGL with few labels</h3>
        <p className="takeaway">
          Starting from the HDFS model did not help: training from scratch on the same few
          labels was better, and LightGBM was best.
        </p>
        {transfer.map((group) => (
          <div key={group.setting} className="bar-group">
            <p className="group-title">
              {group.setting === '0%'
                ? 'No BGL labels'
                : `${group.setting} of BGL training windows labelled (${group.rows[0].labelled_windows})`}
            </p>
            <BarList
              caption={`PR-AUC with ${group.setting} labels`}
              bars={group.rows.map((r) => ({
                key: r.model,
                label: TRANSFER[r.model] ?? r.model,
                value: r.pr_auc.mean,
                std: r.pr_auc.std,
                color: r.model.includes('lightgbm') ? modelColor('lightgbm') : modelColor('driftsense'),
              }))}
            />
          </div>
        ))}
      </section>

      <section className="bench-section">
        <h2>What each part of DriftSense adds</h2>
        <p className="takeaway">
          Reading message meanings is what survives rewording: with plain message IDs, F1
          under rewording falls to {f3(e8.find((v) => v.variant === 'no_semantic')!.synonym!.mean)}.
          A plain average handles merged messages better than attention.
        </p>
        <div className="table-wrap">
          <table className="ablation">
            <caption className="visually-hidden">
              Test F1 of each DriftSense variant, mean ± std over 3 seeds, with 20% of lines changed
            </caption>
            <thead>
              <tr>
                <th scope="col">Variant</th>
                <th scope="col">Unchanged</th>
                <th scope="col">Reworded</th>
                <th scope="col">Merged</th>
                <th scope="col">New message</th>
              </tr>
            </thead>
            <tbody>
              {e8.map((v) => (
                <tr key={v.variant}>
                  <th scope="row">{VARIANTS[v.variant] ?? v.variant}</th>
                  {[v.clean, v.synonym, v.merge, v.unseen].map((m, i) => (
                    <td key={i}>
                      {m ? (
                        <>
                          <span className="cell-bar" aria-hidden="true">
                            <span style={{ width: `${m.mean * 100}%` }} />
                          </span>
                          {f3(m.mean)} <span className="muted">± {f3(m.std)}</span>
                        </>
                      ) : (
                        <span className="muted">not run</span>
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted small">
          The random split scores highest because future sessions leak into training; the
          chronological split is the honest one.
        </p>
      </section>

      <section className="bench-section">
        <h2>Speed on a laptop CPU</h2>
        <p className="takeaway">
          Exported to ONNX, one session is scored in about{' '}
          {engines.find((e) => e.engine === 'onnx_fp32')!.latency_ms_p50.toFixed(1)} ms, with the
          same alerts as PyTorch.
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Engine</th>
                <th scope="col">Median ms per session</th>
                <th scope="col">95th percentile ms</th>
                <th scope="col">Model size</th>
                <th scope="col">Test F1</th>
                <th scope="col">Alerts that differ</th>
              </tr>
            </thead>
            <tbody>
              {engines.map((e) => (
                <tr key={e.engine}>
                  <th scope="row">{engineName[e.engine] ?? e.engine}</th>
                  <td>{e.latency_ms_p50.toFixed(2)}</td>
                  <td>{e.latency_ms_p95.toFixed(2)}</td>
                  <td>{Math.round(results.e7.size_bytes[sizeKey[e.engine]] / 1024)} KB</td>
                  <td>{f3(e.f1)}</td>
                  <td>{e.engine === 'pytorch_fp32' ? 'reference' : e.alert_diff}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
