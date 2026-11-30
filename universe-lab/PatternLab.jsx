import { useEffect, useMemo, useRef, useState } from 'react';
import { bondColors } from './pattern-experiment';
import { describeSignature, groupSignature } from './pattern-signature';

// The turn runs only this long after each data change, then the view holds still.
const PULSE_SECONDS = 3;

// Same decorative field as the universe graph, so quarks keep their place in the 2D universe view.
export function quarkPositions(count) {
  return Array.from({ length: count }, (_, index) => {
    if (index === 0) return { x: 0, y: 0 };
    const noise = Math.sin(index * 127.1) * 43758.5453;
    const variation = noise - Math.floor(noise) - 0.5;
    const angle = index * Math.PI * (3 - Math.sqrt(5)) + variation * 0.24 / Math.sqrt(index);
    const distance = 26 * Math.sqrt(index) + variation * 5;
    return { x: distance * Math.cos(angle), y: distance * Math.sin(angle) };
  });
}

// Members sit on a ring with alternating depth, so each group has real 3D shape.
function shapeFor(count) {
  return Array.from({ length: count }, (_, index) => {
    const angle = index * 2 * Math.PI / count;
    return { x: 40 * Math.cos(angle), y: 40 * Math.sin(angle), z: (index % 2 ? 1 : -1) * 22 };
  });
}

function project(point, turn) {
  const x = point.x * Math.cos(turn) + point.z * Math.sin(turn);
  const z = -point.x * Math.sin(turn) + point.z * Math.cos(turn);
  const scale = 240 / (240 - z);
  return { x: 100 + x * scale, y: 78 + point.y * scale, z, scale };
}

export default function PatternLab({ events, bonds, groups, groupSize }) {
  const mapRef = useRef(null);
  const [follow, setFollow] = useState(true);
  const [turn, setTurn] = useState(0);
  // Filtering events and bonds happens once per data change, not on every animation frame.
  const layout = useMemo(() => {
    const quarks = events.filter((event) => event.stage === 'spark' || event.stage === 'reveal');
    // Each complete candidate is keyed by its quark bits and bonds, so repeats collapse into one card with a count.
    const patterns = new Map();
    for (const group of groups) {
      if (!group.complete) continue;
      const groupBonds = bonds.filter((bond) => group.members.includes(bond.quark) && group.members.includes(bond.partner));
      const bits = Object.fromEntries(group.members.map((id) => [id, quarks[id]?.bit]));
      const key = groupSignature(group.members, bits, groupBonds);
      const entry = patterns.get(key);
      if (entry) entry.count += 1;
      else patterns.set(key, { ...group, key, groupBonds, count: 1 });
    }
    const repeats = [...patterns.values()].sort((a, b) => b.count - a.count);
    const items = [{ members: [0], seeder: true, groupBonds: [] }, ...repeats];
    return {
      quarks,
      items,
      repeats,
      height: Math.ceil(items.length / 4) * 150,
      latestGroup: items.findIndex((group) => group.members.includes(quarks.length - 1)),
    };
  }, [events, bonds, groups]);
  const { quarks, items, repeats, height, latestGroup } = layout;
  const width = 800;
  useEffect(() => {
    let frame;
    const start = performance.now();
    const step = (now) => {
      const elapsed = (now - start) / 1000;
      setTurn(elapsed * 0.5);
      if (elapsed < PULSE_SECONDS) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [layout]);
  useEffect(() => {
    if (follow && mapRef.current && latestGroup >= 0) {
      mapRef.current.scrollLeft = (latestGroup % 4) * 200 + 100 - mapRef.current.clientWidth / 2;
      mapRef.current.scrollTop = Math.floor(latestGroup / 4) * 150 + 75 - mapRef.current.clientHeight / 2;
    }
  }, [follow, latestGroup, quarks.length, height]);
  return <figure className="universe-figure">
    <label className="universe-follow"><input type="checkbox" checked={follow}
      onChange={(event) => setFollow(event.target.checked)} /> Follow the newest quark</label>
    <div className="universe-map" ref={mapRef}>
      <svg className="pattern-experiment-graph" width={width} height={height} viewBox={`0 0 ${width} ${height}`}
        role="img" aria-label={`${groups.length} separate candidate and incomplete groups, plus the seeder`}>
        {items.map((group, index) => {
          const x = (index % 4) * 200;
          const y = Math.floor(index / 4) * 150;
          const members = group.members;
          const groupBonds = group.groupBonds;
          const shape = shapeFor(members.length);
          const projected = Object.fromEntries(members.map((id, slot) => [id, project(shape[slot], turn + index * 0.3)]));
          const label = group.seeder ? 'Seeder' : `Pattern ×${group.count} · ${groupBonds.length} bonds`;
          const drawOrder = [...members].sort((a, b) => projected[a].z - projected[b].z);
          return <g key={group.key || 'seeder'} data-pattern-group={group.seeder ? 'seeder' : 'pattern'}
            data-members={members.join(',')} transform={`translate(${x} ${y})`}>
            <rect x={5} y={5} width="190" height="140" rx="8"
              fill={group.seeder ? '#17283e' : '#142d3d'} stroke="#43536c" />
            <text x={100} y={25} textAnchor="middle" fill="#bdcbe0" fontSize="12">{label}</text>
            {!group.seeder && <text x={190} y={22} textAnchor="end" fill="#ffd28a" fontSize="11" fontWeight="bold">×{group.count}</text>}
            {groupBonds.map((bond) => {
              const from = bond.outcome === 'incoming' ? bond.partner : bond.quark;
              const to = bond.outcome === 'incoming' ? bond.quark : bond.partner;
              const color = bond.outcome === 'both' ? 'both' : `${quarks[from].bit}${quarks[to].bit}`;
              const start = projected[from];
              const end = projected[to];
              const distance = Math.hypot(end.x - start.x, end.y - start.y) || 1;
              const dx = (end.x - start.x) / distance;
              const dy = (end.y - start.y) / distance;
              const strength = bond.outcome === 'both' ? bond.outgoing : Math.max(bond.outgoing, bond.incoming);
              return <line key={`${Math.min(from, to)}-${Math.max(from, to)}`}
                x1={start.x + dx * 9} y1={start.y + dy * 9} x2={end.x - dx * 9} y2={end.y - dy * 9}
                stroke={bondColors[color]} strokeWidth={2 * strength}>
                <title>{bond.outcome === 'both' ? `#${from + 1} ↔ #${to + 1}: strength 0.25 each`
                  : `#${from + 1} → #${to + 1}: strength 0.5`}</title>
              </line>;
            })}
            {drawOrder.map((id) => {
              const point = projected[id];
              const radius = 9 * point.scale;
              return <g key={id}>
                <title>{id === 0 ? '#1: the original seeder' : `#${id + 1}: ${quarks[id].bit}`}</title>
                <circle cx={point.x} cy={point.y} r={radius}
                  fill={id === 0 ? '#b8622c' : quarks[id].bit ? '#15727b' : '#354a79'}
                  stroke={id === 0 ? '#ffd28a' : quarks[id].bit ? '#78e5dc' : '#9daeff'} strokeWidth="1.5" />
                <text x={point.x} y={point.y + 3.5 * point.scale} textAnchor="middle" fill="#fff" fontSize={10 * point.scale}>{quarks[id].bit}</text>
                <text x={point.x} y={point.y + 18 * point.scale} textAnchor="middle" fill="#bdcbe0" fontSize={8 * point.scale}>#{id + 1}</text>
              </g>;
            })}
          </g>;
        })}
      </svg>
    </div>
    <figcaption>Each card is one unique pattern of {groupSize} quarks, drawn in 3D; ×N is how many complete groups matched it.
      It turns for {PULSE_SECONDS} seconds after each change, then holds still. Spacing is visual only, not physical repulsion.
      {' '}{groups.filter((group) => group.complete).length} complete groups became {repeats.length} unique patterns;{' '}
      {groups.filter((group) => !group.complete).length} incomplete groups are not shown.</figcaption>
    <div className="pattern-repeats" aria-label="Repeat counts">
      <strong>Repeat counter:</strong> {repeats.length} unique patterns.
      <ol>{repeats.map((group) => <li key={group.key}>×{group.count} · {describeSignature(group.key)}</li>)}</ol>
    </div>
  </figure>;
}
