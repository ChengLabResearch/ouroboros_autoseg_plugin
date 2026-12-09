import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { viteStaticCopy } from 'vite-plugin-static-copy'
import webfontDownload from 'vite-plugin-webfont-dl'
// @ts-expect-error - Node builtin types are not configured in this repo's tsconfig.node.
import { execFileSync } from 'child_process'
// @ts-expect-error - Node builtin types are not configured in this repo's tsconfig.node.
import { existsSync, readFileSync } from 'fs'
// @ts-expect-error - Node builtin types are not configured in this repo's tsconfig.node.
import { join } from 'path'

type ComposeService = {
	State?: string
	state?: string
}

type BuildSessionStatus = {
	compose_file?: string
	phase?: string
	error?: string | null
	session_id?: string | null
}

type MiddlewareResponse = {
	setHeader: (name: string, value: string) => void
	end: (body: string) => void
}

type MiddlewareHandler = (_req: unknown, res: MiddlewareResponse) => void

type ViteServerLike = {
	middlewares: {
		use: (path: string, handler: MiddlewareHandler) => void
	}
}

function asComposeService(value: unknown): ComposeService | null {
	if (!value || typeof value !== 'object') return null
	const raw = value as Record<string, unknown>
	const state = typeof raw.state === 'string' ? raw.state : undefined
	const State = typeof raw.State === 'string' ? raw.State : undefined
	return { state, State }
}

function parseComposePsJson(raw: string): ComposeService[] {
	const trimmed = raw.trim()
	if (!trimmed) return []

	try {
		const parsed: unknown = JSON.parse(trimmed)
		if (Array.isArray(parsed)) {
			return parsed
				.map(asComposeService)
				.filter((service): service is ComposeService => Boolean(service))
		}
		const service = asComposeService(parsed)
		return service ? [service] : []
	} catch {
		// Older/newer compose versions may output one JSON object per line.
		return trimmed
			.split('\n')
			.filter((line) => line.trim().indexOf('{') === 0)
			.map((line) => {
				try {
					return asComposeService(JSON.parse(line))
				} catch {
					return null
				}
			})
			.filter((service): service is ComposeService => Boolean(service))
	}
}

function dockerStatusPlugin() {
	const statusFile = join('.', '.docker-build-status.json')

	function readBuildSessionStatus(): BuildSessionStatus | null {
		if (!existsSync(statusFile)) return null
		try {
			const parsed: unknown = JSON.parse(readFileSync(statusFile, 'utf8'))
			if (!parsed || typeof parsed !== 'object') return null
			return parsed as BuildSessionStatus
		} catch {
			return null
		}
	}

	const handler: MiddlewareHandler = (_req, res) => {
		let services: ComposeService[] = []
		let dockerError: string | null = null
		const session = readBuildSessionStatus()
		const sessionPhase = typeof session?.phase === 'string' ? session.phase : null

		const waitingForDocker = sessionPhase === 'waiting-for-docker'
		if (!waitingForDocker) {
			try {
				const composePath = join('backend', session?.compose_file ?? 'compose.yml')
				const output = execFileSync('docker', [
					'compose', '-f', composePath, 'ps', '--all', '--format', 'json', 'our_autoseg'
				], { encoding: 'utf8' })
				services = parseComposePsJson(output)
			} catch (error: unknown) {
				dockerError = error instanceof Error ? error.message : 'Docker query failed'
			}
		}

		const states = services.map((s) =>
			String(s.State ?? s.state ?? '').toLowerCase()
		)
		const hasServices = services.length > 0
		const isRunning = states.indexOf('running') >= 0
		const hasExited = states.some((s) => s === 'exited' || s === 'dead')
		const sessionInProgress =
			sessionPhase === 'initializing' ||
			sessionPhase === 'building' ||
			sessionPhase === 'starting'
		const sessionError = sessionPhase === 'error'
		const sessionRunning = sessionPhase === 'running'

		const composeStepStatus = sessionError
			? 'error'
			: dockerError
			? 'error'
			: sessionRunning
				? 'completed'
				: sessionInProgress
					? 'in_progress'
			: hasServices
				? 'completed'
				: 'in_progress'
		const containerStepStatus = isRunning
			? 'completed'
			: sessionError || hasExited
				? 'error'
				: 'in_progress'

		const payload = {
			is_ready: isRunning,
			initialization_steps: waitingForDocker ? [
				{ name: 'Waiting for Docker', status: 'pending' }
			] : [
				{ name: 'Docker Compose', status: composeStepStatus },
				{ name: 'Container Startup', status: containerStepStatus }
			],
			start_time: null,
			ready_time: null,
			error: session?.error ?? dockerError,
			session_id: session?.session_id ?? null
		}

		res.setHeader('Content-Type', 'application/json')
		res.end(JSON.stringify(payload))
	}

	return {
		name: 'docker-status-plugin',
		configureServer(server: ViteServerLike) {
			server.middlewares.use('/docker-status', handler)
		},
		configurePreviewServer(server: ViteServerLike) {
			server.middlewares.use('/docker-status', handler)
		}
	}
}

// https://vitejs.dev/config/
export default defineConfig({
	base: './',
	server: {
		proxy: {
			'/api': {
				target: 'http://localhost:8686',
				changeOrigin: true,
				timeout: 60 * 60 * 1000,
				proxyTimeout: 60 * 60 * 1000,
				configure: (proxy) => {
					// Backend is expected to be unavailable briefly during docker startup.
					// Swallow proxy error logs to avoid noisy dev output.
					const proxyWithOn = proxy as { on?: (event: string, listener: () => void) => void }
					proxyWithOn.on?.('error', () => {
						return
					})
				},
				rewrite: (path) => path.replace(/^\/api/, '')
			}
		}
	},
	plugins: [
		react(),
		// Match the parent Ouroboros app's font loading exactly. Without this,
		// the plugin falls back to system sans-serif and browser-synthesized
		// bold, which renders lighter/thinner than the parent's real Poppins.
		webfontDownload([
			'https://fonts.googleapis.com/css2?family=Poppins:ital,wght@0,100;0,200;0,300;0,400;0,500;0,600;0,700;0,800;0,900;1,100;1,200;1,300;1,400;1,500;1,600;1,700;1,800;1,900&display=swap'
		]),
		dockerStatusPlugin(),
		viteStaticCopy({
			targets: [
				{
					src: 'package.json',
					dest: '.'
				},
				{
					src: [
						'backend/*',
						'!backend/target',
						'!backend/.venv',
						'!backend/__pycache__',
						'!backend/.pytest_cache'
					],
					dest: '.'
				}
			]
		})
	]
})
