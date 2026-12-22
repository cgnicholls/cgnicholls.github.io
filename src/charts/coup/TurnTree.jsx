const TurnTree = () => {
  const edge = 'var(--c-chart-axis)',
    accent = 'var(--c-chart-categorical-1)',
    ink = 'var(--c-text-primary)',
    quiet = 'var(--c-text-secondary)';
  const box = (cx, y, w, h) => (
    <rect x={cx - w / 2} y={y} width={w} height={h} rx='8' fill='none' stroke={edge} strokeWidth='1.25' />
  );
  return (
    <svg
      viewBox='0 0 520 520'
      role='img'
      aria-label='The bot solves this turn itself and asks a network about the rest'
      fontSize='13'
    >
      <defs>
        <marker
          id='turn-arrow'
          viewBox='0 0 10 10'
          refX='9'
          refY='5'
          markerWidth='6'
          markerHeight='6'
          orient='auto-start-reverse'
        >
          <path d='M0 0L10 5L0 10z' fill={edge} />
        </marker>
        <marker
          id='ask-arrow'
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
      <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
        The bot solves this turn itself
      </text>
      <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
        and asks a network about the rest
      </text>
      <g fill='none' stroke={edge} strokeWidth='1.25'>
        <path d='M305 118V138H170V158' markerEnd='url(#turn-arrow)' />
        <path d='M305 138H440V158' markerEnd='url(#turn-arrow)' />
        <path d='M170 194V214H80V234' markerEnd='url(#turn-arrow)' />
        <path d='M170 214H260V234' markerEnd='url(#turn-arrow)' />
        <path d='M80 270V310' markerEnd='url(#turn-arrow)' />
        <path d='M260 270V290H200V310' markerEnd='url(#turn-arrow)' />
        <path d='M260 290H320V310' markerEnd='url(#turn-arrow)' />
        <path d='M440 194V310' strokeDasharray='4 4' markerEnd='url(#turn-arrow)' />
      </g>
      <g fill='none' stroke={accent} strokeWidth='1.5'>
        <path d='M80 382V418' markerStart='url(#ask-arrow)' markerEnd='url(#ask-arrow)' />
        <path d='M200 382V418' markerStart='url(#ask-arrow)' markerEnd='url(#ask-arrow)' />
        <path d='M320 382V418' markerStart='url(#ask-arrow)' markerEnd='url(#ask-arrow)' />
        <path d='M440 382V418' markerStart='url(#ask-arrow)' markerEnd='url(#ask-arrow)' />
      </g>
      <g>
        {box(305, 66, 246, 52)}
        <text x='305' y='88' textAnchor='middle' fontWeight='600' fill={ink}>
          Start of the turn
        </text>
        <text x='305' y='106' textAnchor='middle' fontSize='12' fill={quiet}>
          coins, face-up cards and both lists
        </text>
      </g>
      <g>
        {box(170, 158, 128, 36)}
        <text x='170' y='181' textAnchor='middle' fill={ink}>
          Claim the Duke
        </text>
      </g>
      <g>
        {box(440, 158, 112, 36)}
        <text x='440' y='181' textAnchor='middle' fill={ink}>
          Other actions
        </text>
      </g>
      <g>
        {box(80, 234, 112, 36)}
        <text x='80' y='257' textAnchor='middle' fill={ink}>
          Let it pass
        </text>
      </g>
      <g>
        {box(260, 234, 112, 36)}
        <text x='260' y='257' textAnchor='middle' fill={ink}>
          Challenge it
        </text>
      </g>
      <g>
        {box(80, 310, 112, 70)}
        <text x='80' y='332' textAnchor='middle' fontWeight='600' fill={ink}>
          Tax stands
        </text>
        <text x='80' y='350' textAnchor='middle' fontSize='12' fill={quiet}>
          claimer gains
        </text>
        <text x='80' y='366' textAnchor='middle' fontSize='12' fill={quiet}>
          3 coins
        </text>
      </g>
      <g>
        {box(200, 310, 112, 70)}
        <text x='200' y='332' textAnchor='middle' fontWeight='600' fill={ink}>
          It was true
        </text>
        <text x='200' y='350' textAnchor='middle' fontSize='12' fill={quiet}>
          challenger
        </text>
        <text x='200' y='366' textAnchor='middle' fontSize='12' fill={quiet}>
          loses a card
        </text>
      </g>
      <g>
        {box(320, 310, 112, 70)}
        <text x='320' y='332' textAnchor='middle' fontWeight='600' fill={ink}>
          It was a bluff
        </text>
        <text x='320' y='350' textAnchor='middle' fontSize='12' fill={quiet}>
          claimer
        </text>
        <text x='320' y='366' textAnchor='middle' fontSize='12' fill={quiet}>
          loses a card
        </text>
      </g>
      <g>
        {box(440, 310, 112, 70)}
        <text x='440' y='332' textAnchor='middle' fontWeight='600' fill={ink}>
          More endings
        </text>
        <text x='440' y='350' textAnchor='middle' fontSize='12' fill={quiet}>
          up to 172
        </text>
        <text x='440' y='366' textAnchor='middle' fontSize='12' fill={quiet}>
          in all
        </text>
      </g>
      <text x='90' y='405' fontSize='12' fill={quiet}>
        position in,
      </text>
      <text x='210' y='405' fontSize='12' fill={quiet}>
        win chances out
      </text>
      <g>
        <rect
          x='24'
          y='420'
          width='472'
          height='76'
          rx='8'
          fill={accent}
          fillOpacity='0.12'
          stroke={accent}
          strokeWidth='2'
        />
        <text x='260' y='443' textAnchor='middle' fontWeight='600' fill={ink}>
          Neural network
        </text>
        <text x='260' y='462' textAnchor='middle' fontSize='12' fill={ink}>
          Given the coins, cards and lists at that ending,
        </text>
        <text x='260' y='479' textAnchor='middle' fontSize='12' fill={ink}>
          how often does each hand win?
        </text>
      </g>
    </svg>
  );
};

export default TurnTree;
