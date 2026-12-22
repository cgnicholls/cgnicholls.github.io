import { Chart } from '../Chart.jsx';

const BluffRates = () => (
  <Chart
    sources={{
      rows: [
        { t: 1, capcon: 0, asscap: 0, asscon: 0, concon: 0 },
        { t: 2, capcon: 35.4, asscap: 30.2, asscon: 45.5, concon: 39.4 },
        { t: 3, capcon: 16.8, asscap: 16.2, asscon: 26.7, concon: 22.2 },
        { t: 4, capcon: 7.8, asscap: 7.6, asscon: 20.9, concon: 10.4 },
        { t: 5, capcon: 18.6, asscap: 16.3, asscon: 26.6, concon: 18.1 },
        { t: 6, capcon: 17.2, asscap: 15.6, asscon: 27.6, concon: 18.1 },
        { t: 7, capcon: 21.7, asscap: 19.5, asscon: 29.6, concon: 20.2 },
        { t: 8, capcon: 28, asscap: 24.6, asscon: 32.1, concon: 23.2 },
        { t: 9, capcon: 27.8, asscap: 23.5, asscon: 31.4, concon: 20.7 },
        { t: 10, capcon: 33.7, asscap: 27.7, asscon: 37.5, concon: 24.8 },
        { t: 12, capcon: 37, asscap: 30.6, asscon: 36.1, concon: 19.2 },
        { t: 14, capcon: 44.7, asscap: 36.3, asscon: 37.9, concon: 15.1 },
        { t: 16, capcon: 53.3, asscap: 42.8, asscon: 38.5, concon: 11.1 },
        { t: 18, capcon: 62.1, asscap: 49.8, asscon: 38.8, concon: 8.2 },
        { t: 20, capcon: 69.8, asscap: 55.6, asscon: 39.1, concon: 6 },
        { t: 24, capcon: 79.2, asscap: 61, asscon: 38.4, concon: 3.5 },
        { t: 28, capcon: 81.4, asscap: 62.5, asscon: 37.4, concon: 2.4 },
        { t: 32, capcon: 76.3, asscap: 60.2, asscon: 36, concon: 3.6 },
        { t: 36, capcon: 70.8, asscap: 57.6, asscon: 34.4, concon: 3.5 },
        { t: 40, capcon: 66.3, asscap: 56.5, asscon: 36.1, concon: 4.6 },
        { t: 44, capcon: 68.6, asscap: 60.4, asscon: 37.8, concon: 3.6 },
        { t: 48, capcon: 73.9, asscap: 63.1, asscon: 37.7, concon: 2.8 },
        { t: 52, capcon: 79, asscap: 64.4, asscon: 37.1, concon: 2.2 },
        { t: 56, capcon: 82.3, asscap: 65.1, asscon: 37.2, concon: 1.8 },
        { t: 60, capcon: 83.2, asscap: 65.4, asscon: 37.6, concon: 1.5 },
        { t: 70, capcon: 81.8, asscap: 64.6, asscon: 38.4, concon: 1.3 },
        { t: 80, capcon: 82.3, asscap: 63.1, asscon: 39, concon: 2 },
        { t: 90, capcon: 86.3, asscap: 61.9, asscon: 39.6, concon: 1.4 },
        { t: 100, capcon: 85.1, asscap: 60.5, asscon: 40, concon: 1.5 },
        { t: 120, capcon: 86.5, asscap: 60.1, asscon: 40.4, concon: 1.8 },
        { t: 140, capcon: 87.9, asscap: 59.7, asscon: 40.2, concon: 1.8 },
        { t: 160, capcon: 88.7, asscap: 58.9, asscon: 39.8, concon: 1.5 },
        { t: 180, capcon: 89.5, asscap: 58.7, asscon: 40.3, concon: 1.6 },
        { t: 200, capcon: 89.6, asscap: 58.7, asscon: 40.4, concon: 1.6 },
      ],
    }}
  >
    {({ rows, datum }) => {
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)';
      const left = 52,
        right = 352,
        x = (t) => left + (Math.log(t) / Math.log(200)) * (right - left),
        y = (v) => 326 - v * 2.3;
      const val = (r, k) =>
        k === 'capcon' ? r.capcon : k === 'asscap' ? r.asscap : k === 'asscon' ? r.asscon : r.concon;
      const line = (k) =>
        rows.map((r, i) => `${i ? 'L' : 'M'}${x(r.t).toFixed(1)} ${y(val(r, k)).toFixed(1)}`).join('');
      const last = rows.at(-1);
      return (
        <svg
          viewBox='0 0 520 380'
          role='img'
          aria-label='Each hand without a Duke finds its own bluffing rate'
          fontSize='12'
        >
          <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
            Each hand without a Duke finds its own bluffing rate
          </text>
          <text x='20' y='48' fontSize='12.5' fill={quiet}>
            how often it has opened with a fake Duke so far, on average
          </text>
          <g>
            {[0, 25, 50, 75, 100].map((v) => (
              <g key={v}>
                <line
                  x1={left}
                  x2={right}
                  y1={y(v)}
                  y2={y(v)}
                  stroke={v === 0 ? 'var(--c-chart-axis)' : 'var(--c-chart-grid)'}
                />
                <text x={left - 8} y={y(v) + 4} textAnchor='end' fontSize='11.5' fill={quiet}>{`${v}%`}</text>
              </g>
            ))}
          </g>
          <path d={line('concon')} fill='none' stroke={muted} strokeWidth='2' />
          <path d={line('asscon')} fill='none' stroke={muted} strokeWidth='2' />
          <path d={line('asscap')} fill='none' stroke={muted} strokeWidth='2' />
          <path d={line('capcon')} fill='none' stroke={accent} strokeWidth='2.5' />
          {rows.map((r) => (
            <g key={r.t}>
              <circle cx={x(r.t)} cy={y(r.concon)} r='2' fill={muted} {...datum(r, 'concon')}>
                <title>{`Round ${r.t}: Two Contessas ${r.concon.toFixed(0)}%`}</title>
              </circle>
              <circle cx={x(r.t)} cy={y(r.asscon)} r='2' fill={muted} {...datum(r, 'asscon')}>
                <title>{`Round ${r.t}: Assassin + Contessa ${r.asscon.toFixed(0)}%`}</title>
              </circle>
              <circle cx={x(r.t)} cy={y(r.asscap)} r='2' fill={muted} {...datum(r, 'asscap')}>
                <title>{`Round ${r.t}: Assassin + Captain ${r.asscap.toFixed(0)}%`}</title>
              </circle>
              <circle cx={x(r.t)} cy={y(r.capcon)} r='2.5' fill={accent} {...datum(r, 'capcon')}>
                <title>{`Round ${r.t}: Captain + Contessa ${r.capcon.toFixed(0)}%`}</title>
              </circle>
            </g>
          ))}
          <text
            x={right + 9}
            y={y(last.capcon) + 4}
            fontSize='13'
            fontWeight='600'
            fill={ink}
            {...datum(last, 'capcon')}
          >{`${Math.round(last.capcon)}%`}</text>
          <text x='394' y={y(last.capcon) + 4} fontSize='12' fill={ink}>
            Captain + Contessa
          </text>
          <text
            x={right + 9}
            y={y(last.asscap) + 4}
            fontSize='13'
            fontWeight='600'
            fill={quiet}
            {...datum(last, 'asscap')}
          >{`${Math.round(last.asscap)}%`}</text>
          <text x='394' y={y(last.asscap) + 4} fontSize='12' fill={quiet}>
            Assassin + Captain
          </text>
          <text
            x={right + 9}
            y={y(last.asscon) + 4}
            fontSize='13'
            fontWeight='600'
            fill={quiet}
            {...datum(last, 'asscon')}
          >{`${Math.round(last.asscon)}%`}</text>
          <text x='394' y={y(last.asscon) + 4} fontSize='12' fill={quiet}>
            Assassin + Contessa
          </text>
          <text
            x={right + 9}
            y={y(last.concon) + 2}
            fontSize='13'
            fontWeight='600'
            fill={quiet}
            {...datum(last, 'concon')}
          >{`${Math.round(last.concon)}%`}</text>
          <text x='394' y={y(last.concon) + 2} fontSize='12' fill={quiet}>
            Two Contessas
          </text>
          <g>
            {[1, 2, 5, 10, 20, 50, 100, 200].map((t) => (
              <text key={t} x={x(t)} y='345' textAnchor='middle' fontSize='11.5' fill={quiet}>
                {t}
              </text>
            ))}
            <text x={(left + right) / 2} y='365' textAnchor='middle' fontSize='12' fill={quiet}>
              Round of the search
            </text>
          </g>
        </svg>
      );
    }}
  </Chart>
);

export default BluffRates;
