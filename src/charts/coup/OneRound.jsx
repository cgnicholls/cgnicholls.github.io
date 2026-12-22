const OneRound = () => {
  const edge = 'var(--c-chart-axis)',
    accent = 'var(--c-chart-categorical-1)',
    ink = 'var(--c-text-primary)',
    quiet = 'var(--c-text-secondary)';
  const box = (y) => (
    <rect x='150' y={y} width='220' height='60' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
  );
  return (
    <svg
      viewBox='0 0 520 432'
      role='img'
      aria-label='One round: play the plan out, score it, learn from it'
      fontSize='13'
    >
      <defs>
        <marker
          id='round-arrow'
          viewBox='0 0 10 10'
          refX='9'
          refY='5'
          markerWidth='7'
          markerHeight='7'
          orient='auto-start-reverse'
        >
          <path d='M0 0L10 5L0 10z' fill={edge} />
        </marker>
        <marker
          id='round-ask'
          viewBox='0 0 10 10'
          refX='9'
          refY='5'
          markerWidth='6'
          markerHeight='6'
          orient='auto-start-reverse'
        >
          <path d='M0 0L10 5L0 10z' fill={accent} />
        </marker>
      </defs>
      <text x='20' y='28' fontSize='15' fontWeight='600' fill={ink}>
        One round: play the plan out, score it, learn from it
      </text>
      <g fill='none' stroke={edge} strokeWidth='2'>
        <path d='M196 116V246' markerEnd='url(#round-arrow)' />
        <path d='M324 248V118' markerEnd='url(#round-arrow)' />
      </g>
      <path
        d='M260 312V346'
        fill='none'
        stroke={accent}
        strokeWidth='1.5'
        markerStart='url(#round-ask)'
        markerEnd='url(#round-ask)'
      />
      <g>
        {box(56)}
        <text x='260' y='81' textAnchor='middle' fontWeight='600' fill={ink}>
          The plan
        </text>
        <text x='260' y='101' textAnchor='middle' fontSize='12' fill={quiet}>
          a row of chances for every hand
        </text>
      </g>
      <g>
        {box(250)}
        <text x='260' y='275' textAnchor='middle' fontWeight='600' fill={ink}>
          The endings of the turn
        </text>
        <text x='260' y='295' textAnchor='middle' fontSize='12' fill={quiet}>
          a score for every hand
        </text>
      </g>
      <g>
        <rect
          x='150'
          y='348'
          width='220'
          height='60'
          rx='8'
          fill={accent}
          fillOpacity='0.12'
          stroke={accent}
          strokeWidth='2'
        />
        <text x='260' y='373' textAnchor='middle' fontWeight='600' fill={ink}>
          Neural network
        </text>
        <text x='260' y='393' textAnchor='middle' fontSize='12' fill={ink}>
          for endings where play goes on
        </text>
      </g>
      <text x='182' y='162' textAnchor='end' fontWeight='600' fill={ink}>
        1. Go down
      </text>
      <text x='182' y='181' textAnchor='end' fontSize='12' fill={quiet}>
        how likely is each
      </text>
      <text x='182' y='197' textAnchor='end' fontSize='12' fill={quiet}>
        hand to get here?
      </text>
      <text x='384' y='266' fontWeight='600' fill={ink}>
        2. Score
      </text>
      <text x='384' y='285' fontSize='12' fill={quiet}>
        win, loss, or ask
      </text>
      <text x='384' y='301' fontSize='12' fill={quiet}>
        the network
      </text>
      <text x='338' y='162' fontWeight='600' fill={ink}>
        3. Come back up
      </text>
      <text x='338' y='181' fontSize='12' fill={quiet}>
        how good was each
      </text>
      <text x='338' y='197' fontSize='12' fill={quiet}>
        option for each hand?
      </text>
      <text x='384' y='72' fontWeight='600' fill={ink}>
        4. Adjust
      </text>
      <text x='384' y='91' fontSize='12' fill={quiet}>
        play more of what
      </text>
      <text x='384' y='107' fontSize='12' fill={quiet}>
        did better
      </text>
    </svg>
  );
};

export default OneRound;
