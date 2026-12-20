/** The browser decoders against the Python ones (fixtures from tools/make_fixtures.py on branch slim-app). */
import { describe, expect, it } from 'vitest';
import maltese from './fixtures/decode-maltese.json';
import tangram from './fixtures/decode-tangram.json';
import curvy from './fixtures/decode-curvy.json';
import { decodeExact as mExact, decodeJson as mJson, decodeProbs } from '../src/local/maltese/decode';
import { decodeExact as tExact, decodeJson as tJson, decodeLogp as tLogp } from '../src/local/tangram/decode';
import { decodeExact as cExact, decodeJson as cJson, decodeLogp as cLogp } from '../src/local/curvy/decode';

const flat = (rows: number[][]) => Float64Array.from(rows.flat());
const codes = (ps: { code: string }[]) => ps.map((p) => p.code);

describe('Maltese Gear Cube decoder', () => {
  maltese.forEach((c: any, i: number) => {
    it(`case ${i} (${c.kind})`, () => {
      const d = mJson(c.kind === 'exact' ? mExact(c.input) : decodeProbs(flat(c.input.cells), flat(c.input.gearColour), flat(c.input.gearQuarter)));
      const want = c.output;
      expect(d.legal).toBe(want.legal);
      expect(codes(d.problems)).toEqual(codes(want.problems));
      expect(d.observation).toEqual(want.observation);
      expect(d.state144).toEqual(want.state144);
      expect(d.rotation).toBe(want.rotation);
      expect(d.corrections.map((x) => [x.kind, x.index, x.decoded])).toEqual(want.corrections.map((x: any) => [x.kind, x.index, x.decoded]));
      expect(d.cellConfidence).toEqual(want.cellConfidence);
    });
  });
});

describe('Tangram Cube Extreme decoder', () => {
  tangram.forEach((c: any, i: number) => {
    it(`case ${i} (${c.kind})`, () => {
      const d = tJson(c.kind === 'exact' ? tExact(c.input) : tLogp(flat(c.input)));
      const want = c.output;
      expect(d.legal).toBe(want.legal);
      expect(codes(d.problems)).toEqual(codes(want.problems));
      expect(d.observation).toEqual(want.observation);
      expect(d.corrections.map((x) => x.position)).toEqual(want.corrections.map((x: any) => x.position));
      expect(d.loglik).toBeCloseTo(want.loglik, 2);
      expect(d.repairs.length).toBe(want.repairs.length);
    });
  });
});

describe('Curvy Copter Plus decoder', () => {
  curvy.forEach((c: any, i: number) => {
    it(`case ${i} (${c.kind})`, async () => {
      const d = cJson(c.kind === 'exact' ? await cExact(c.input) : await cLogp(flat(c.input)));
      const want = c.output;
      expect(d.legal).toBe(want.legal);
      expect(codes(d.problems)).toEqual(codes(want.problems));
      // An impossible hand-edit has several equally close real arrangements (the integer program ties); the two
      // HiGHS builds may pick different ones. Then the score and the number of marked stickers must agree.
      if (want.legal || c.kind !== 'exact') expect(d.observation).toEqual(want.observation);
      else expect(d.problems.map((p) => p.positions.length)).toEqual(want.problems.map((p: any) => p.positions.length));
      expect(d.cubeShape).toBe(want.cubeShape);
      expect(d.checked).toBe(want.checked);
      expect(d.loglik).toBeCloseTo(want.loglik, 2);
    }, 60_000);
  });
});
