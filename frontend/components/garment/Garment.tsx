import { palette, type Product } from "@/app/catalog";

const drawings = {
  knit: (
    <>
      <path d="M49 22L27 30 9 86 22 91 35 56 33 98Q60 102 87 98L85 56 98 91 111 86 93 30 71 22Q60 30 49 22Z" />
      <path d="M49 22Q60 39 71 22M27 30L35 56M93 30L85 56M33 91Q60 95 87 91M11 79L25 84M95 84L109 79" />
      <g className="thread">
        {[40, 50, 60, 70, 80].map((x) => (
          <path
            key={x}
            d={`M${x} 35q-5 4 0 9t0 9t0 9t0 9t0 9t0 9m0 -54q5 4 0 9t0 9t0 9t0 9t0 9t0 9`}
          />
        ))}
        {[37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77, 81].map((x) => (
          <path key={x} d={`M${x} 94v4`} />
        ))}
      </g>
    </>
  ),
  dress: (
    <>
      <path
        d="M42 29L46 11Q47 9 49 11L52 29M68 29L71 11Q73 9 74 11L78 29"
        fill="none"
      />
      <path d="M41 25Q60 41 79 25Q79 33 73 46C70 53 87 78 94 104Q88 110 81 108T67 108T53 108T39 108Q31 111 26 104C33 78 50 53 47 46Q41 33 41 25Z" />
      <path
        className="thread"
        d="M42 27Q57 49 78 27M48 47Q59 51 72 47M51 56Q49 78 38 102M67 53Q77 80 77 106M60 70L57 104M48 50L57 55"
      />
    </>
  ),
  bag: (
    <>
      <path d="M24 59C26 -1 94 -1 96 59L88 60C86 8 34 8 32 60Z" />
      <path d="M22 47Q60 78 98 47L104 84Q103 102 60 102Q17 102 16 84Z" />
      <path
        className="thread"
        d="M23 53Q60 82 97 53M26 55L23 83Q21 97 60 97Q99 97 97 83L94 55"
      />
      <path d="M21 44L33 49 31 56 19 51ZM99 44L87 49 89 56 101 51Z" />
      <rect x="54" y="70" width="12" height="7" rx="2" />
    </>
  ),
  blazer: (
    <>
      <path d="M48 18L25 27 14 96 26 98 36 55 30 103 54 104 60 94 66 104 90 103 84 55 94 98 106 96 95 27 72 18Z" />
      <path d="M49 19L60 63 71 19Z" fill="var(--paper)" />
      <path d="M49 18L37 36 46 37 42 43 60 65ZM71 18L83 36 74 37 78 43 60 65Z" />
      <path d="M60 65V94M25 27L36 55M95 27L84 55M37 75H51V80H37ZM69 75H83V80H69ZM72 52L82 50" />
      <circle cx="64" cy="70" r="1.5" />
      <circle cx="64" cy="83" r="1.5" />
    </>
  ),
  jeans: (
    <>
      <path d="M34 13H86L92 107H65L60 49 55 107H28Z" />
      <path d="M34 21H86M57 21V42Q64 40 64 34V21M34 38Q48 38 48 21M72 21Q72 38 86 38M43 13V22M77 13V22M29 101H55M65 101H91" />
      <circle cx="60" cy="17" r="1" />
    </>
  ),
  pants: (
    <>
      <path d="M36 14H84L99 106H64L60 48 56 106H21Z" />
      <path d="M36 22H84M60 22V48M48 23L37 101M72 23L83 101M42 23L32 40M78 23L88 40" />
    </>
  ),
  skirt: (
    <>
      <path d="M40 21H80L100 94Q60 107 20 94Z" />
      <path d="M39 29H81M45 29L31 95M52 29L45 98M60 29V99M68 29L75 98M75 29L89 95" />
    </>
  ),
  shirt: (
    <>
      <path d="M48 18L25 28 10 92 23 96 35 54 31 98Q60 108 89 98L85 54 97 96 110 92 95 28 72 18Z" />
      <path d="M48 18L43 35 60 29 77 35 72 18 60 29ZM60 30V103M25 28L35 54M95 28L85 54M12 85L25 89M95 89L108 85M69 45H81V57L75 60 69 57Z" />
      {[41, 53, 65, 77, 89].map((y) => (
        <circle key={y} cx="64" cy={y} r="1" />
      ))}
    </>
  ),
  tee: (
    <>
      <path d="M46 23L26 30 9 55 26 65 34 54V98H86V54L94 65 111 55 94 30 74 23Q60 37 46 23Z" />
      <path d="M41 25Q60 48 79 25M34 92H86M12 51L29 61M91 61L108 51" />
    </>
  ),
  cardigan: (
    <>
      <path d="M46 20L27 29 10 89 24 94 35 57 32 99H88L85 57 96 94 110 89 93 29 74 20 60 59Z" />
      <path d="M41 23L56 61V99M79 23L64 61V99M33 92H87M95 87L107 82M13 82L25 87" />
      {[65, 76, 87].map((y) => (
        <circle key={y} cx="60" cy={y} r="1.5" />
      ))}
    </>
  ),
  coat: (
    <>
      <path d="M45 12L22 23 12 82 25 85 35 41 29 110H91L85 41 95 85 108 82 98 23 75 12Z" />
      <path d="M45 12L60 47 75 12 82 28 72 29 78 36 60 47 42 36 48 29 38 28ZM34 54H86V60H34ZM60 61V110M45 69L36 82M75 69L84 82M58 57L48 78M62 57L68 86" />
    </>
  ),
  shoe: (
    <g transform="rotate(-26 60 60)">
      <path d="M8 43Q19 35 41 44L69 57Q102 58 108 72Q115 87 77 87L39 75 36 80H9Z" />
      <path d="M9 68L42 70 78 81Q101 83 109 75M14 43Q20 66 54 51M57 47L70 53 58 70 45 65ZM70 57Q102 65 98 72Q92 79 60 68" />
    </g>
  ),
};

export function Garment({ product }: { product: Product }) {
  const [paper, fill, stroke] = palette[product.color];
  return (
    <div
      className="garment"
      style={
        {
          backgroundColor: paper,
          color: stroke,
          "--paper": paper,
        } as React.CSSProperties
      }
    >
      <svg
        viewBox="0 0 120 120"
        aria-hidden="true"
        fill={fill}
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
        strokeLinecap="round"
      >
        {drawings[product.shape]}
      </svg>
    </div>
  );
}
