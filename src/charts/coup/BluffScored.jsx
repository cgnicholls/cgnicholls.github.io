const BluffScored = () => {
  const edge = 'var(--c-chart-axis)',
    accent = 'var(--c-chart-categorical-1)',
    ink = 'var(--c-text-primary)',
    quiet = 'var(--c-text-secondary)';
  return (
    <svg
      viewBox='0 0 520 408'
      role='img'
      aria-label='What the same bluff is worth in round 2 and in round 200'
      fontSize='12.5'
    >
      <defs>
        <marker
          id='branch-arrow'
          viewBox='0 0 10 10'
          refX='9'
          refY='5'
          markerWidth='6'
          markerHeight='6'
          orient='auto-start-reverse'
        >
          <path d='M0 0L10 5L0 10z' fill={edge} />
        </marker>
      </defs>
      <text x='20' y='28' fontSize='15' fontWeight='600' fill={ink}>
        What the same bluff is worth in round 2 and in round 200
      </text>
      <g>
        <text x='20' y='68' fontSize='13' fontWeight='600' fill={ink}>
          Round 2
        </text>
        <g fill='none' stroke={edge} strokeWidth='1.25'>
          <path d='M150 131H164V104H286' markerEnd='url(#branch-arrow)' />
          <path d='M150 131H164V158H286' strokeDasharray='4 4' markerEnd='url(#branch-arrow)' />
        </g>
        <rect x='20' y='106' width='130' height='50' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='85' y='127' textAnchor='middle' fontWeight='600' fill={ink}>
          A fake Duke
        </text>
        <text x='85' y='144' textAnchor='middle' fontSize='11.5' fill={quiet}>
          Captain + Contessa
        </text>
        <text x='224' y='97' textAnchor='middle' fontSize='12' fill={ink}>
          let it pass 100%
        </text>
        <text x='224' y='151' textAnchor='middle' fontSize='12' fill={quiet}>
          challenge 0%
        </text>
        <rect
          x='288'
          y='82'
          width='212'
          height='44'
          rx='8'
          fill={accent}
          fillOpacity='0.12'
          stroke={accent}
          strokeWidth='2'
        />
        <text x='394' y='100' textAnchor='middle' fontWeight='600' fill={ink}>
          It works: 3 coins more
        </text>
        <text x='394' y='117' textAnchor='middle' fontSize='12' fill={ink}>
          network: wins 79.1%
        </text>
        <rect x='288' y='136' width='212' height='44' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='394' y='154' textAnchor='middle' fontWeight='600' fill={ink}>
          Caught: one card left
        </text>
        <text x='394' y='171' textAnchor='middle' fontSize='12' fill={quiet}>
          does not happen yet
        </text>
        <text x='20' y='206' fontSize='13' fill={ink}>
          Together: 1 × 79.1 = <tspan fontWeight='600'>79.1%</tspan>
        </text>
      </g>
      <line x1='20' x2='500' y1='226' y2='226' stroke='var(--c-chart-grid)' />
      <g>
        <text x='20' y='254' fontSize='13' fontWeight='600' fill={ink}>
          Round 200
        </text>
        <g fill='none' stroke={edge} strokeWidth='1.25'>
          <path d='M150 317H164V290H286' markerEnd='url(#branch-arrow)' />
          <path d='M150 317H164V344H286' markerEnd='url(#branch-arrow)' />
        </g>
        <rect x='20' y='292' width='130' height='50' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='85' y='313' textAnchor='middle' fontWeight='600' fill={ink}>
          A fake Duke
        </text>
        <text x='85' y='330' textAnchor='middle' fontSize='11.5' fill={quiet}>
          Captain + Contessa
        </text>
        <text x='224' y='283' textAnchor='middle' fontSize='12' fill={ink}>
          let it pass 75.3%
        </text>
        <text x='224' y='337' textAnchor='middle' fontSize='12' fill={ink}>
          challenge 24.7%
        </text>
        <rect
          x='288'
          y='268'
          width='212'
          height='44'
          rx='8'
          fill={accent}
          fillOpacity='0.12'
          stroke={accent}
          strokeWidth='2'
        />
        <text x='394' y='286' textAnchor='middle' fontWeight='600' fill={ink}>
          It works: 3 coins more
        </text>
        <text x='394' y='303' textAnchor='middle' fontSize='12' fill={ink}>
          network: wins 54.9%
        </text>
        <rect
          x='288'
          y='322'
          width='212'
          height='44'
          rx='8'
          fill={accent}
          fillOpacity='0.12'
          stroke={accent}
          strokeWidth='2'
        />
        <text x='394' y='340' textAnchor='middle' fontWeight='600' fill={ink}>
          Caught: one card left
        </text>
        <text x='394' y='357' textAnchor='middle' fontSize='12' fill={ink}>
          network: wins 2.4%
        </text>
        <text x='20' y='392' fontSize='13' fill={ink}>
          Together: 0.753 × 54.9 + 0.247 × 2.4 = <tspan fontWeight='600'>41.9%</tspan>
        </text>
      </g>
    </svg>
  );
};

export default BluffScored;
