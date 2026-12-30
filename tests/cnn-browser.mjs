import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { mkdir } from 'node:fs/promises'
import { chromium } from 'playwright'
import { preview } from 'vite'

const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe'
const server=await preview({preview:{host:'127.0.0.1',port:0,strictPort:true}})
const origin='http://127.0.0.1:'+server.httpServer.address().port
let browser
try{
  browser=await chromium.launch({executablePath:process.env.LAB_CHROMIUM||(existsSync(chrome)?chrome:undefined)})
  await mkdir('artifacts',{recursive:true})
  for(const width of [1440,1280]){
    const context=await browser.newContext({viewport:{width,height:900},colorScheme:'light'})
    const page=await context.newPage()
    page.setDefaultTimeout(10000)
    const errors=[]
    const external=[]
    page.on('pageerror',e=>errors.push(e.message))
    page.on('request',r=>{if(!r.url().startsWith(origin+'/')&&!r.url().startsWith('blob:'))external.push(r.url())})
    await page.goto(origin+'/#/cnn')
    await page.getByRole('heading',{name:'CNN 与视觉骨干'}).waitFor()
    await page.evaluate(()=>document.fonts.ready)
    await page.screenshot({path:`artifacts/cnn-home-${width}.png`})
    const conv=page.locator('#cnn-play')
    const current=await conv.locator('[data-result] .cnn-formula').textContent()
    await conv.getByRole('button',{name:'单步 MAC'}).click()
    assert.notEqual(await conv.locator('[data-result] .cnn-formula').textContent(),current)
    await conv.getByRole('button',{name:'下一个输出'}).click()
    assert.match(await conv.locator('[data-result]').textContent(),/Output · \(0, 1\)/)
    await conv.locator('[data-kind]').selectOption('Depthwise Conv2D')
    assert.match(await conv.locator('[data-result]').textContent(),/C0…C0/)
    await conv.locator('[data-kind]').selectOption('Depthwise Separable Conv')
    assert.match(await conv.locator('[data-result]').textContent(),/Pointwise 第二级/)
    await conv.screenshot({path:`artifacts/cnn-operator-${width}.png`})
    await page.locator('#cnn-other select').selectOption('LayerNorm')
    assert.equal(await page.locator('#cnn-other .katex-error').count(),0)
    await page.locator('#cnn-other input').fill('4')
    assert.match(await page.locator('#cnn-other .cnn-formula').textContent(),/x = 4/)
    await page.goto(origin+'/#/cnn/resnet')
    await page.locator('#cnn-metrics').waitFor()
    assert.match(await page.locator('#cnn-metrics').textContent(),/25,557,032/)
    await page.locator('#cnn-level').selectOption('block')
    assert.match(await page.locator('#cnn-diagram').textContent(),/\[Cout, Cin\/G, Kh, Kw\]/)
    await page.locator('#cnn-shape').selectOption('numeric')
    assert.match(await page.locator('#cnn-diagram').textContent(),/\[64, 3, 7, 7\]/)
    const node=page.locator('#cnn-diagram [data-op="Stem.conv"]')
    await node.scrollIntoViewIfNeeded()
    const beforeScroll=await page.evaluate(()=>scrollY)
    await node.click()
    assert.equal(await page.evaluate(()=>scrollY),beforeScroll)
    const bar=page.locator('#cnn-timeline [data-event="Stem.conv"]').first()
    assert.equal(await bar.getAttribute('aria-pressed'),'true')
    await bar.click()
    assert.equal(await node.getAttribute('aria-pressed'),'true')
    assert.match(await page.locator('#cnn-operator').textContent(),/118,013,952 MAC/)
    await page.locator('#cnn-hw summary').click()
    const timing=await page.locator('#cnn-trace-status').textContent()
    await page.locator('[data-hw="mp"]').fill('8')
    assert.notEqual(await page.locator('#cnn-trace-status').textContent(),timing)
    await page.locator('[data-setting="memory"]').selectOption('finite')
    assert.match(await page.locator('#cnn-trace-status').textContent(),/有限访存/)
    assert.ok(await page.locator('#cnn-timeline .lane.AGU .event').count()>0)
    await page.locator('#cnn-life-peak').click()
    assert.ok(await page.locator('.cnn-life-track').count()>0)
    await page.locator('[data-model-root="resnet"]').evaluate(el=>el.scrollIntoView())
    await page.locator('#cnn-diagram').screenshot({path:`artifacts/cnn-dag-${width}.png`})
    await page.locator('#cnn-timeline').screenshot({path:`artifacts/cnn-trace-${width}.png`})
    for(const [key,expected] of [['mobile','5,483,032'],['yolo','[1, 84, 8400]'],['nafnet','[1, 3, 256, 256]'],['swin','28,288,354'],['scunet','17,946,072']]){
      await page.getByRole('navigation',{name:'学习板块'}).locator('[href="#/cnn/'+key+'"]').click()
      const panel=page.locator('[data-model-root="'+key+'"] #cnn-metrics')
      await panel.waitFor()
      assert.ok((await panel.textContent()).includes(expected))
      if(key==='nafnet'){
        await page.locator('[data-setting="preset"]').selectOption('1080,1920')
        assert.match(await panel.textContent(),/\[1, 3, 1080, 1920\]/)
      }
      if(key==='swin'){
        await page.getByRole('button',{name:'Shift + Mask'}).click()
        await page.locator('#cnn-window-demo [data-token="0"]').click()
        assert.ok(await page.locator('#cnn-window-demo .masked').count()>0)
      }
      if(key==='scunet'){
        assert.match(await page.locator('#cnn-branch').textContent(),/相邻两 Tile/)
        const comparison=await page.locator('#cnn-branch').textContent()
        await page.locator('#cnn-sc-tile').selectOption('32')
        assert.notEqual(await page.locator('#cnn-branch').textContent(),comparison)
        await page.locator('#cnn-branch').screenshot({path:`artifacts/cnn-branch-${width}.png`})
      }
    }
    await page.locator('#cnn-hardware-demo [name="d"]').fill('2')
    assert.match(await page.locator('#cnn-hardware-demo').textContent(),/K_eff = 2 × \(3 − 1\) \+ 1 = 5/)
    await page.locator('#cnn-hardware-demo').screenshot({path:`artifacts/cnn-halo-${width}.png`})
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width)
    assert.deepEqual(errors,[])
    assert.deepEqual(external,[])
    await context.close()
    console.log('CNN Chromium '+width+'px passed')
  }
}finally{
  await browser?.close()
  server.httpServer.close()
}

