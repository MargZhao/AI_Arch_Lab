import { createReadStream } from 'node:fs'
import { stat } from 'node:fs/promises'
import { createServer } from 'node:http'
import { extname, isAbsolute, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = process.argv[3] ? resolve(process.argv[3]) : fileURLToPath(new URL('./site/', import.meta.url))
const host = '127.0.0.1'
const port = Number(process.argv[2] ?? 4173)
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  console.error('Choose a port between 1 and 65535.')
  process.exit(1)
}
if (!(await stat(resolve(root, 'index.html')).catch(() => undefined))?.isFile()) {
  console.error(`Site index.html is missing from ${root}.`)
  process.exit(1)
}

const types = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.drawio': 'application/xml',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
}

const server = createServer(async (request, response) => {
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    response.writeHead(405, { Allow: 'GET, HEAD' }).end()
    return
  }

  let pathname
  try {
    pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname)
  } catch {
    response.writeHead(400).end()
    return
  }
  const file = resolve(root, '.' + (pathname === '/' ? '/index.html' : pathname))
  const requested = relative(root, file)
  if (requested === '..' || requested.startsWith('..' + sep) || isAbsolute(requested)) {
    response.writeHead(403).end()
    return
  }

  const info = await stat(file).catch(() => undefined)
  if (!info?.isFile()) {
    response.writeHead(404).end()
    return
  }
  response.writeHead(200, {
    'Content-Type': types[extname(file)] ?? 'application/octet-stream',
    'Content-Length': info.size,
    'X-Content-Type-Options': 'nosniff',
  })
  if (request.method === 'HEAD') {
    response.end()
    return
  }

  const stream = createReadStream(file)
  stream.on('error', () => response.destroy())
  stream.pipe(response)
})

server.on('error', error => {
  console.error(error.code === 'EADDRINUSE'
    ? `Port ${port} is in use. Run start-local.cmd with a different port, for example: start-local.cmd 4180`
    : error.message)
  process.exitCode = 1
})
server.listen(port, host, () => {
  console.log(`AI Architecture Lab: http://${host}:${port}/#/vit`)
  console.log('Press Ctrl+C to stop.')
})
