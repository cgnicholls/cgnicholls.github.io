import { Chart } from '../Chart.jsx';

const CardWinRates = () => (
  <Chart
    sources={{
      rows: [
        { card: 'Duke', start: 62.2, last: 39.1, main: true },
        { card: 'Ambassador', start: 52.0, last: 54.0, main: false },
        { card: 'Captain', start: 49.5, last: 53.8, main: false },
        { card: 'Contessa', start: 44.9, last: 37.9, main: false },
        { card: 'Assassin', start: 43.5, last: 55.9, main: true },
      ],
    }}
  >
    {({ rows, datum }) => {
      const xl = 162,
        xr = 352;
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)';
      const y = (v) => 122 + (64 - v) * 8.4;
      const val = (r, k) => (k === 'start' ? r.start : r.last);
      const place = (k) => {
        let prev = -99;
        return rows
          .map((r) => ({ r, y: y(val(r, k)) }))
          .sort((a, b) => a.y - b.y)
          .map((d) => {
            prev = Math.max(d.y, prev + 17);
            return { r: d.r, y: prev };
          });
      };
      return (
        <svg
          viewBox='0 0 520 368'
          role='img'
          aria-label='The Duke is the card to start with, the Assassin the card to finish with'
          fontSize='13'
        >
          <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
            The Duke is the card to start with,
          </text>
          <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
            the Assassin the card to finish with
          </text>
          <text x='20' y='66' fontSize='12' fill={quiet}>
            How often a player holding the card goes on to win
          </text>
          <text x={xl} y='100' textAnchor='middle' fontSize='12.5' fontWeight='600' fill={ink}>
            in the starting hand
          </text>
          <text x={xr} y='100' textAnchor='middle' fontSize='12.5' fontWeight='600' fill={ink}>
            as the last card, one each
          </text>
          <line x1={xl} x2={xl} y1='112' y2='352' stroke='var(--c-chart-axis)' />
          <line x1={xr} x2={xr} y1='112' y2='352' stroke='var(--c-chart-axis)' />
          <g>
            {rows.map((r) => (
              <g key={r.card}>
                <line
                  x1={xl}
                  x2={xr}
                  y1={y(r.start)}
                  y2={y(r.last)}
                  stroke={r.main ? accent : muted}
                  strokeWidth={r.main ? 2.5 : 2}
                  {...datum(r)}
                >
                  <title>{`${r.card}: wins ${r.start.toFixed(0)}% from the starting hand, ${r.last.toFixed(0)}% as the last card`}</title>
                </line>
                <circle cx={xl} cy={y(r.start)} r='4' fill={r.main ? accent : muted} {...datum(r, 'start')} />
                <circle cx={xr} cy={y(r.last)} r='4' fill={r.main ? accent : muted} {...datum(r, 'last')} />
              </g>
            ))}
            {place('start').map((d) => (
              <text
                key={d.r.card}
                x={xl - 12}
                y={d.y + 4}
                textAnchor='end'
                fontWeight={d.r.main ? 600 : 400}
                fill={ink}
                {...datum(d.r, 'start')}
              >{`${d.r.card} ${Math.round(d.r.start)}%`}</text>
            ))}
            {place('last').map((d) => (
              <text
                key={d.r.card}
                x={xr + 12}
                y={d.y + 4}
                fontWeight={d.r.main ? 600 : 400}
                fill={ink}
                {...datum(d.r, 'last')}
              >{`${Math.round(d.r.last)}% ${d.r.card}`}</text>
            ))}
          </g>
        </svg>
      );
    }}
  </Chart>
);

export default CardWinRates;
