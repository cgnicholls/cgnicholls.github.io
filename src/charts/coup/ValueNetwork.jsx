const ValueNetwork = () => {
  const edge = 'var(--c-chart-axis)',
    accent = 'var(--c-chart-categorical-1)',
    ink = 'var(--c-text-primary)',
    quiet = 'var(--c-text-secondary)';
  return (
    <svg
      viewBox='0 0 520 410'
      role='img'
      aria-label='A position goes in, a win chance for every hand comes out'
      fontSize='13'
    >
      <defs>
        <marker
          id='net-arrow'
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
        A position goes in, a win chance for every hand comes out
      </text>
      <g fill='none' stroke={edge} strokeWidth='1.25'>
        <path d='M136 112V136H260V160' markerEnd='url(#net-arrow)' />
        <path d='M384 112V136H260' />
        <path d='M260 224V246' markerEnd='url(#net-arrow)' />
        <path d='M260 308V330' markerEnd='url(#net-arrow)' />
      </g>
      <g>
        <rect x='20' y='52' width='232' height='60' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='136' y='77' textAnchor='middle' fontWeight='600' fill={ink}>
          Coins and face-up cards
        </text>
        <text x='136' y='97' textAnchor='middle' fontSize='12' fill={quiet}>
          looked up: 256 learned numbers
        </text>
      </g>
      <g>
        <rect x='268' y='52' width='232' height='60' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='384' y='77' textAnchor='middle' fontWeight='600' fill={ink}>
          Both sides' beliefs
        </text>
        <text x='384' y='97' textAnchor='middle' fontSize='12' fill={quiet}>
          30 chances, weighted and added
        </text>
      </g>
      <g>
        <rect
          x='130'
          y='162'
          width='260'
          height='60'
          rx='8'
          fill={accent}
          fillOpacity='0.12'
          stroke={accent}
          strokeWidth='2'
        />
        <text x='260' y='187' textAnchor='middle' fontWeight='600' fill={ink}>
          Three layers of 256 units
        </text>
        <text x='260' y='207' textAnchor='middle' fontSize='12' fill={ink}>
          add up, cut off below zero, pass on
        </text>
      </g>
      <g>
        <rect x='130' y='248' width='260' height='60' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='260' y='273' textAnchor='middle' fontWeight='600' fill={ink}>
          30 win chances
        </text>
        <text x='260' y='293' textAnchor='middle' fontSize='12' fill={quiet}>
          one for each hand on each side
        </text>
      </g>
      <g>
        <rect x='130' y='332' width='260' height='60' rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
        <text x='260' y='357' textAnchor='middle' fontWeight='600' fill={ink}>
          Balance the books
        </text>
        <text x='260' y='377' textAnchor='middle' fontSize='12' fill={quiet}>
          one side's gain is the other's loss
        </text>
      </g>
    </svg>
  );
};

export default ValueNetwork;
