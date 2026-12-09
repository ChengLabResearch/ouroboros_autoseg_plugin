const { config, upAll, downAll } = require('docker-compose')
const { join } = require('path')
const { execFileSync } = require('child_process')
const { writeFileSync } = require('fs')

const containerFolder = join(__dirname, 'backend')
const statusFile = join(__dirname, '.docker-build-status.json')
const serviceName = 'our_autoseg'
const sessionId = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
const state = {
    session_id: sessionId,
    service: serviceName,
    compose_file: null,
    phase: 'initializing',
    started_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    error: null
}

function writeStatus(patch = {}) {
    Object.assign(state, patch)
    state.updated_at = new Date().toISOString()
    try {
        writeFileSync(statusFile, JSON.stringify(state, null, 2))
    } catch (e) {
        console.error('Failed to write docker status file:', e)
    }
}

function checkGpu() {
    try {
        execFileSync('nvidia-smi', { stdio: 'ignore' })
        return true
    } catch (e) {
        return false
    }
}

const hasGpu = checkGpu()
const composeFile = hasGpu ? 'compose.gpu.dev.yml' : 'compose.dev.yml'
state.compose_file = composeFile

console.log(`Hardware check: ${hasGpu ? 'NVIDIA GPU detected' : 'no GPU detected'}`)
const composeOptions = { cwd: containerFolder, config: composeFile, log: false }
let retryTimer
let retryDelay = 5000

function composeError(error) {
    return error.err?.trim() || error.message || String(error)
}

async function findDevImage(daemonPlatform) {
    const { data } = await config(composeOptions)
    const service = data.config.services[serviceName]
    const build = service.build
    const variant = hasGpu ? 'cuda' : 'cpu'

    // Local Compose build overrides (e.g. a different CUDA compute capability)
    // are outside the CI fingerprint. Let Compose build those on their own terms.
    const canonicalBuild = !service.image && build?.context === containerFolder
        && (build.dockerfile ?? 'Dockerfile') === 'Dockerfile'
        && build.target === (hasGpu ? 'cuda-runtime' : 'runtime')
        && Object.keys(build).every(key => ['context', 'dockerfile', 'target', 'labels'].includes(key))
        && Object.keys(build.labels ?? {}).every(key => [
            'io.ouroboros.build.fingerprint', 'io.ouroboros.build.variant'
        ].includes(key))
    if (!canonicalBuild) return {}

    const { buildFingerprint } = await import('./scripts/backend-build-fingerprint.mjs')
    const { fingerprint } = await buildFingerprint({
        root: __dirname,
        variant,
        platform: service.platform || process.env.DOCKER_DEFAULT_PLATFORM || daemonPlatform
    })
    // --all includes CI images kept by digest after their local tag moved.
    const matches = execFileSync('docker', [
        'image', 'ls', '--all', '--quiet', '--no-trunc',
        '--filter', `label=io.ouroboros.build.fingerprint=${fingerprint}`,
        '--filter', `label=io.ouroboros.build.variant=${variant}`
    ], { encoding: 'utf8' }).trim()
    return { fingerprint, image: matches.split(/\s+/)[0] }
}

async function startWhenDockerIsReady() {
    let daemonPlatform
    try {
        daemonPlatform = execFileSync('docker', ['version', '--format', '{{.Server.Os}}/{{.Server.Arch}}'], {
            encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], timeout: 5000
        }).trim()
    } catch {
        if (state.phase !== 'waiting-for-docker') {
            console.log('Waiting for Docker to start...')
            writeStatus({ phase: 'waiting-for-docker' })
        }
        retryTimer = setTimeout(startWhenDockerIsReady, retryDelay)
        retryDelay = Math.min(retryDelay * 2, 30000)
        return
    }

    try {
        const { fingerprint, image } = await findDevImage(daemonPlatform)
        if (state.phase === 'stopping') return

        console.log(image
            ? `Reusing local ${image} with backend fingerprint ${fingerprint}`
            : `Building the backend image (${fingerprint || 'custom Compose build settings'})`)
        writeStatus({ phase: image ? 'starting' : 'building' })
        await upAll({
            ...composeOptions,
            env: {
                ...process.env,
                OUROBOROS_DEV_BACKEND_IMAGE: image || '',
                OUROBOROS_DEV_BUILD_FINGERPRINT: fingerprint || ''
            },
            commandOptions: image ? ['--no-build', '--pull', 'never'] : ['--build']
        })
        if (state.phase !== 'stopping') writeStatus({ phase: 'running', ready_at: new Date().toISOString() })
    } catch (error) {
        if (state.phase === 'stopping') return
        writeStatus({ phase: 'error', error: composeError(error) })
        console.error('Failed to start plugin docker environment.', error)
    }
}

async function cleanup() {
    clearTimeout(retryTimer)
    if (state.phase === 'stopping') return
    try {
        if (state.phase !== 'waiting-for-docker') {
            console.log('Shutting down Docker container')
            writeStatus({ phase: 'stopping' })
            await downAll(composeOptions)
        }
        writeStatus({ phase: 'stopped', stopped_at: new Date().toISOString() })
    } catch (error) {
        writeStatus({ phase: 'error', error: composeError(error) })
        console.error(error)
    }
    process.exit()
}

process.on('SIGINT', cleanup)
process.on('SIGTERM', cleanup)
writeStatus()
startWhenDockerIsReady()
setInterval(() => {}, 1000)
