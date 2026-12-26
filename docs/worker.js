'use strict';
// Numeric computation is offloaded only on static HTTP(S) hosts.
importScripts('solver.js');
self.onmessage = ({data}) => {
  try {
    const runs = data.map(cfg=>Film.solve(cfg));
    self.postMessage({runs}, runs.flatMap(r=>r.frames.map(v=>v.buffer)));
  } catch(err) {
    self.postMessage({error: err.message});
  }
};
