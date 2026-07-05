import http from 'http';

const req = http.request({
  hostname: 'localhost',
  port: 3000,
  path: '/api/edit',
  method: 'POST',
  headers: {
    'Accept': 'application/json'
  }
}, (res) => {
  console.log(`STATUS: ${res.statusCode}`);
  res.on('data', (chunk) => {
    console.log(`BODY: ${chunk}`);
  });
});

req.on('error', (e) => {
  console.error(`problem with request: ${e.message}`);
});
req.end();
