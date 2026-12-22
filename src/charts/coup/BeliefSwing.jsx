import { Chart } from '../Chart.jsx';

const BeliefSwing = () => (
  <Chart
    sources={{
      rows: [
        { t: 1, belief: 99.9, win: 79.1 },
        { t: 2, belief: 36.0, win: 48.8 },
        { t: 3, belief: 62.2, win: 62.2 },
        { t: 4, belief: 77.4, win: 71.0 },
        { t: 5, belief: 61.3, win: 60.5 },
        { t: 6, belief: 67.2, win: 64.2 },
        { t: 7, belief: 66.8, win: 63.5 },
        { t: 8, belief: 62.4, win: 60.2 },
        { t: 9, belief: 67.2, win: 61.9 },
        { t: 10, belief: 62.6, win: 59.1 },
        { t: 12, belief: 64.0, win: 58.8 },
        { t: 14, belief: 63.2, win: 57.7 },
        { t: 16, belief: 62.9, win: 56.8 },
        { t: 18, belief: 62.5, win: 55.9 },
        { t: 20, belief: 62.1, win: 55.3 },
        { t: 24, belief: 62.1, win: 54.7 },
        { t: 28, belief: 62.1, win: 54.5 },
        { t: 30, belief: 62.3, win: 54.8 },
        { t: 35, belief: 63.5, win: 55.9 },
        { t: 40, belief: 63.0, win: 56.0 },
        { t: 45, belief: 62.4, win: 55.7 },
        { t: 50, belief: 61.9, win: 55.1 },
        { t: 60, belief: 61.9, win: 54.4 },
        { t: 70, belief: 61.8, win: 54.7 },
        { t: 80, belief: 61.9, win: 54.9 },
        { t: 100, belief: 61.7, win: 54.9 },
        { t: 120, belief: 61.6, win: 55.0 },
        { t: 140, belief: 61.5, win: 54.9 },
        { t: 160, belief: 61.5, win: 54.9 },
        { t: 180, belief: 61.4, win: 54.9 },
        { t: 200, belief: 61.4, win: 54.9 },
      ],
    }}
  >
    {({ rows, datum }) => {
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)';
      const left = 52,
        right = 462,
        x = (t) => left + (Math.log(t) / Math.log(200)) * (right - left),
        y = (v) => 344 - (v - 30) * 3.4;
      const val = (r, k) => (k === 'belief' ? r.belief : r.win);
      const line = (k) =>
        rows.map((r, i) => `${i ? 'L' : 'M'}${x(r.t).toFixed(1)} ${y(val(r, k)).toFixed(1)}`).join('');
      const last = rows.at(-1);
      return (
        <svg
          viewBox='0 0 520 396'
          role='img'
          aria-label='The more a claim is believed, the more a bluff is worth, until the two settle'
          fontSize='12'
        >
          <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
            The more a claim is believed, the more
          </text>
          <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
            a bluff is worth, until the two settle
          </text>
          <line x1='20' x2='42' y1='66' y2='66' stroke={muted} strokeWidth='2.5' />
          <text x='48' y='70' fontSize='12' fill={quiet}>
            how likely a Duke is, after hearing Tax
          </text>
          <line x1='20' x2='42' y1='84' y2='84' stroke={accent} strokeWidth='2.5' />
          <text x='48' y='88' fontSize='12' fill={quiet}>
            how often Captain + Contessa wins after an unchallenged Tax
          </text>
          <g>
            {[40, 60, 80, 100].map((v) => (
              <g key={v}>
                <line x1={left} x2={right} y1={y(v)} y2={y(v)} stroke='var(--c-chart-grid)' />
                <text x={left - 8} y={y(v) + 4} textAnchor='end' fontSize='11.5' fill={quiet}>{`${v}%`}</text>
              </g>
            ))}
          </g>
          <path d={line('belief')} fill='none' stroke={muted} strokeWidth='2.5' />
          <path d={line('win')} fill='none' stroke={accent} strokeWidth='2.5' />
          {rows.map((r) => (
            <g key={r.t}>
              <circle cx={x(r.t)} cy={y(r.belief)} r='2.5' fill={muted} {...datum(r, 'belief')}>
                <title>{`Round ${r.t}: a Duke is ${r.belief.toFixed(0)}% likely`}</title>
              </circle>
              <circle cx={x(r.t)} cy={y(r.win)} r='2.5' fill={accent} {...datum(r, 'win')}>
                <title>{`Round ${r.t}: the bluff wins ${r.win.toFixed(0)}%`}</title>
              </circle>
            </g>
          ))}
          <text
            x={right + 9}
            y={y(last.belief) + 4}
            fontSize='13'
            fontWeight='600'
            fill={quiet}
            {...datum(last, 'belief')}
          >{`${Math.round(last.belief)}%`}</text>
          <text
            x={right + 9}
            y={y(last.win) + 5}
            fontSize='13'
            fontWeight='600'
            fill={ink}
            {...datum(last, 'win')}
          >{`${Math.round(last.win)}%`}</text>
          <g>
            {[1, 2, 5, 10, 20, 50, 100, 200].map((t) => (
              <text key={t} x={x(t)} y='362' textAnchor='middle' fontSize='11.5' fill={quiet}>
                {t}
              </text>
            ))}
            <text x={(left + right) / 2} y='381' textAnchor='middle' fontSize='12' fill={quiet}>
              Round of the search
            </text>
          </g>
        </svg>
      );
    }}
  </Chart>
);

export default BeliefSwing;
