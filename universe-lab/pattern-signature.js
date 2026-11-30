// Two finished groups are the same pattern when their quark bits and directed bonds match after reordering members.
function permutations(items) {
  if (items.length <= 1) return [items];
  return items.flatMap((item, index) =>
    permutations([...items.slice(0, index), ...items.slice(index + 1)]).map((rest) => [item, ...rest]));
}

export function groupSignature(members, bits, bonds) {
  const arcs = bonds.flatMap((bond) => {
    if (bond.outcome === 'both') return [[bond.quark, bond.partner], [bond.partner, bond.quark]];
    return bond.outcome === 'incoming' ? [[bond.partner, bond.quark]] : [[bond.quark, bond.partner]];
  });
  let best = null;
  for (const order of permutations(members)) {
    const slot = new Map(order.map((member, index) => [member, index]));
    const bitText = order.map((member) => bits[member]).join('');
    const arcText = arcs.map(([from, to]) => `${slot.get(from)}>${slot.get(to)}`).sort().join(',');
    const key = `${bitText}|${arcText}`;
    if (best === null || key < best) best = key;
  }
  return best;
}

export function describeSignature(signature) {
  const [bits, arcs] = signature.split('|');
  return arcs ? `bits ${bits} · bonds ${arcs.split(',').join(', ')}` : `bits ${bits} · no bonds`;
}
