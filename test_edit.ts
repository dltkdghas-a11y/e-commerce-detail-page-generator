import fs from 'fs';

async function testEdit() {
  const base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
  const buffer = Buffer.from(base64, "base64");
  const blob = new Blob([buffer], { type: "image/png" });
  
  const formData = new FormData();
  formData.append('imageA', blob, 'a.png');
  formData.append('imageB', blob, 'b.png');
  formData.append('prompt', 'previous prompt text that was very long and had too many words');
  formData.append('userInstruction', '말이 너무 많아서 가독성이 너무 안좋아 수정해줘');
  
  const res = await fetch('http://localhost:3000/api/edit', {
    method: 'POST',
    body: formData as any
  });
  
  console.log('Status:', res.status);
  const text = await res.text();
  fs.writeFileSync('test_out.json', text);
  console.log('Saved to test_out.json');
}
testEdit();
