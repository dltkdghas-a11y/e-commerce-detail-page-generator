import fs from 'fs';

async function test() {
  try {
    const res = await fetch('http://localhost:3000/api/analyze', {
      method: 'POST',
      body: new URLSearchParams(),
    });
    console.log(res.status, await res.text());
  } catch (e) {
    console.error(e);
  }
}

test();
