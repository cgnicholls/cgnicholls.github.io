import { Chart } from '../Chart.jsx';

const ListUpdate = () => (
  <Chart
    sources={{
      rows: [
        { hand: 'Duke + Ambassador', duke: true, before: 8.57, after: 14.31 },
        { hand: 'Duke + Contessa', duke: true, before: 8.57, after: 14.19 },
        { hand: 'Duke + Captain', duke: true, before: 8.57, after: 14.15 },
        { hand: 'Duke + Assassin', duke: true, before: 8.57, after: 14.08 },
        { hand: 'Two Dukes', duke: true, before: 2.86, after: 4.73 },
        { hand: 'Captain + Contessa', duke: false, before: 8.57, after: 13.09 },
        { hand: 'Assassin + Captain', duke: false, before: 8.57, after: 8.56 },
        { hand: 'Assassin + Contessa', duke: false, before: 8.57, after: 5.81 },
        { hand: 'Two Ambassadors', duke: false, before: 2.86, after: 3.9 },
        { hand: 'Ambassador + Contessa', duke: false, before: 8.57, after: 2.9 },
        { hand: 'Assassin + Ambassador', duke: false, before: 8.57, after: 1.8 },
        { hand: 'Two Captains', duke: false, before: 2.86, after: 1.68 },
        { hand: 'Two Assassins', duke: false, before: 2.86, after: 0.36 },
        { hand: 'Captain + Ambassador', duke: false, before: 8.57, after: 0.34 },
        { hand: 'Two Contessas', duke: false, before: 2.86, after: 0.1 },
      ],
    }}
  >
    {({ rows, datum }) => {
      const left = 174,
        k = 21,
        rh = 25;
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)';
      const withDuke = rows.filter((r) => r.duke),
        others = rows.filter((r) => !r.duke);
      const totalBefore = (l) => Math.round(l.reduce((s, r) => s + r.before, 0)),
        totalAfter = (l) => Math.round(l.reduce((s, r) => s + r.after, 0));
      const yA = 108,
        yB = yA + withDuke.length * rh + 42,
        foot = yB + others.length * rh + 4;
      const bar = (r, y) => (
        <g key={r.hand}>
          <text x={left - 10} y={y + 13} textAnchor='end' fontSize='12.5' fill={ink} {...datum(r, 'hand')}>
            {r.hand}
          </text>
          <rect x={left} y={y + 1} width={r.before * k} height='8' fill={muted} {...datum(r, 'before')}>
            <title>{`${r.hand}: ${r.before.toFixed(1)}% before the claim`}</title>
          </rect>
          <rect x={left} y={y + 9} width={r.after * k} height='8' fill={accent} {...datum(r, 'after')}>
            <title>{`${r.hand}: ${r.after.toFixed(1)}% after the claim`}</title>
          </rect>
        </g>
      );
      return (
        <svg
          viewBox={`0 0 520 ${foot + 34}`}
          role='img'
          aria-label='Hearing Tax lifts the chance of a Duke from 37% to 61%'
          fontSize='12'
        >
          <text x='20' y='28' fontSize='15' fontWeight='600' fill={ink}>
            Hearing Tax lifts the chance of a Duke from 37% to 61%
          </text>
          <rect x='20' y='43' width='20' height='8' fill={muted} />
          <text x='46' y='51' fontSize='12' fill={quiet}>
            chance before the claim
          </text>
          <rect x='214' y='43' width='20' height='8' fill={accent} />
          <text x='240' y='51' fontSize='12' fill={quiet}>
            after an opening Tax
          </text>
          <g>
            {[0, 5, 10, 15].map((v) => (
              <g key={v}>
                <line
                  x1={left + v * k}
                  x2={left + v * k}
                  y1={yA - 4}
                  y2={yA + withDuke.length * rh}
                  stroke={v === 0 ? 'var(--c-chart-axis)' : 'var(--c-chart-grid)'}
                />
                <line
                  x1={left + v * k}
                  x2={left + v * k}
                  y1={yB - 4}
                  y2={foot}
                  stroke={v === 0 ? 'var(--c-chart-axis)' : 'var(--c-chart-grid)'}
                />
                <text
                  x={left + v * k}
                  y={foot + 18}
                  textAnchor='middle'
                  fontSize='11.5'
                  fill={quiet}
                >{`${v}%`}</text>
              </g>
            ))}
          </g>
          <g>
            <text
              x='20'
              y={yA - 12}
              fontSize='13'
              fontWeight='600'
              fill={ink}
            >{`Hands with a Duke: ${totalBefore(withDuke)}% before, ${totalAfter(withDuke)}% after`}</text>
            {withDuke.map((r, i) => bar(r, yA + i * rh))}
          </g>
          <g>
            <text
              x='20'
              y={yB - 12}
              fontSize='13'
              fontWeight='600'
              fill={ink}
            >{`Hands without one: ${totalBefore(others)}% before, ${totalAfter(others)}% after`}</text>
            {others.map((r, i) => bar(r, yB + i * rh))}
          </g>
        </svg>
      );
    }}
  </Chart>
);

export default ListUpdate;
