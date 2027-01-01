// OpenAI Codex. Run with node tests/hw2_movies.cjs. Use CHROME_PATH for a custom H.264-capable browser.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const runtime = path.join(os.homedir(), '.cache', 'codex-runtimes', 'codex-primary-runtime', 'dependencies', 'node');
const {chromium} = require(require.resolve('playwright', {paths:[__dirname, runtime]}));
const executablePath = process.env.CHROME_PATH || [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  chromium.executablePath()
].find(file => fs.existsSync(file));
const viewer = pathToFileURL(path.resolve(__dirname, '../docs/index.html')).href;

async function check(page) {
  const errors = [], requests = [];
  const movie = page.locator('#studyMovie');
  const summary = page.locator('#studyMovies summary');
  const play = () => movie.evaluate(video => video.play());
  const paused = () => page.waitForFunction(() => document.querySelector('#studyMovie').paused);
  page.setDefaultTimeout(15000);
  page.on('pageerror', error => errors.push(String(error)));
  page.on('request', req => {
    if (req.url().includes('/media/')) requests.push(req.url().split('/').pop());
  });
  await page.route(/^https?:/, route => route.abort());

  async function checkClip(key) {
    await movie.waitFor();
    await page.waitForFunction(key => {
      const video = document.querySelector('#studyMovie');
      return video.dataset.movie === key && (video.error || video.readyState >= 2);
    }, key);
    const info = await movie.evaluate(v => ({
      error:v.error?.message, duration:v.duration, width:v.videoWidth, height:v.videoHeight,
      paused:v.paused, controls:v.controls, src:v.currentSrc, poster:v.poster
    }));
    assert.ifError(info.error);
    assert(info.controls && info.paused);
    assert(Math.abs(info.duration - 20.1) < 0.01);
    assert.equal(info.width * 9, info.height * 16);
    assert(info.src.endsWith('/media/hw2-'+key+'.mp4'));
    assert(info.poster.endsWith('/media/hw2-'+key+'.jpg'));
    assert.equal(await page.locator('#studyMovieChoices [aria-pressed=true]').getAttribute('data-movie'), key);
    for (const id of ['#studyMovieOpen', '#studyMovieSave']) {
      assert.equal(await page.locator(id).evaluate(a => a.href), info.src);
    }
    assert(await page.locator('#studyMovieError').isHidden());
  }
  async function layout(width, name) {
    await page.setViewportSize({width, height:width>900?1020:844});
    assert(await page.locator('#studyMovies').evaluate(el =>
      el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth
    ), 'Video panel overflows at '+width);
    if (name && process.env.HW2_SCREENSHOTS) {
      await page.evaluate(() => window.scrollTo({top:0,behavior:'instant'}));
      // Let the browser's native buffering animation fade in optional previews.
      await page.waitForTimeout(800);
      await page.screenshot({path:path.join(process.env.HW2_SCREENSHOTS, name+'.png')});
    }
  }
  await page.goto(viewer);
  await page.click('a[href="#hw2"]');
  await page.locator('#studyResults').waitFor();
  assert.deepEqual(requests, [], 'Normal HW1/HW2 visits must not preload either video');
  await summary.click();
  await checkClip('models');
  assert(!requests.some(file => file.includes('residuals')));
  await layout(1440,'hw2-movies');
  for (const time of [7, 10, 0]) {
    await page.locator('#studyMovieJumps [data-time="'+time+'"]').click();
    await page.waitForFunction(t => {
      const v = document.querySelector('#studyMovie');
      return v.paused && !v.seeking && v.readyState >= 2 && Math.abs(v.currentTime-2*t)<0.01;
    }, time);
  }
  await play();
  await page.click('button[data-movie="residuals"]');
  await checkClip('residuals');
  assert.match(await page.innerText('#studyMovieCaption'), /0\.1/);
  await layout(390,'hw2-movies-mobile');
  await layout(320);
  await page.click('#lang');
  assert.match(await summary.innerText(), /Comparison videos/);
  await layout(320);
  await layout(390,'hw2-movies-mobile-en');
  await play();
  await summary.click();
  await paused();
  await summary.click();
  await play();
  await page.click('#assignments a[href="#lab"]');
  await paused();
  await page.goto(viewer + '?video=residuals#hw2');
  await checkClip('residuals');
  await page.goto(new URL('./movies.html',viewer).href);
  await page.waitForURL(viewer+'?video=models#hw2');
  await checkClip('models');
  assert.deepEqual(errors, []);
}

(async () => {
  const browser = await chromium.launch({executablePath, headless:true});
  try {
    await check(await browser.newPage());
    console.log('Both MP4s passed local playback, physical-time seeks, navigation and layout checks.');
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode=1;});
