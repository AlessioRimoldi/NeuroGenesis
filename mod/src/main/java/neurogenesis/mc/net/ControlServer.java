package neurogenesis.mc.net;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;

import neurogenesis.mc.Config;
import neurogenesis.mc.NeuroGenesisMod;
import neurogenesis.mc.proto.v1.Error;
import neurogenesis.mc.proto.v1.Request;
import neurogenesis.mc.proto.v1.Response;
import neurogenesis.mc.sim.Lockstep;

/**
 * Serves one Python client at a time and forwards its requests to {@link Lockstep}, which handles them on the server
 * thread. A client that connects while another is attached waits up to {@link #HANDOVER_MILLIS} for it to leave (so
 * clients that follow each other quickly, e.g. one per test, are served), then gets a BUSY error and is disconnected.
 */
public final class ControlServer implements Runnable {
	/** How long a new client waits for the current one to leave before it is told the server is busy. */
	static final long HANDOVER_MILLIS = 2_000;
	/** How long a client that is told BUSY has to send its first request (the answer carries that request's id). */
	private static final int BUSY_READ_TIMEOUT_MILLIS = 5_000;

	private final Config config;
	private final Lockstep lockstep;
	private final Object lock = new Object();
	private volatile boolean running = true;
	private volatile ServerSocket serverSocket;
	private ControlConnection current; // guarded by lock; non-null while a client is attached
	private boolean claimed;          // guarded by lock; a client holds the session (set before its connection exists)

	public ControlServer(Config config, Lockstep lockstep) {
		this.config = config;
		this.lockstep = lockstep;
	}

	public void start() {
		Thread thread = new Thread(this, "NeuroGenesis-Control");
		thread.setDaemon(true);
		thread.start();
	}

	@Override
	public void run() {
		try (ServerSocket socket = new ServerSocket()) {
			serverSocket = socket;
			socket.setReuseAddress(true);
			socket.bind(new InetSocketAddress(config.bindAddress(), config.port()));
			NeuroGenesisMod.LOGGER.info("Control server listening on {}:{}", config.bindAddress(), config.port());
			while (running) {
				Socket client;
				try {
					client = socket.accept();
				} catch (IOException e) {
					if (running) {
						NeuroGenesisMod.LOGGER.warn("Control accept failed: {}", e.toString());
					}
					continue;
				}
				Thread handler = new Thread(() -> admit(client), "NeuroGenesis-Control-Client");
				handler.setDaemon(true);
				handler.start();
			}
		} catch (IOException e) {
			NeuroGenesisMod.LOGGER.error("Control server failed on {}:{}", config.bindAddress(), config.port(), e);
		}
	}

	/** Serves the client once the session is free (waiting up to HANDOVER_MILLIS), else tells it the server is busy. */
	private void admit(Socket client) {
		boolean admitted;
		synchronized (lock) {
			long deadline = System.currentTimeMillis() + HANDOVER_MILLIS;
			long left;
			while (claimed && running && (left = deadline - System.currentTimeMillis()) > 0) {
				try {
					lock.wait(left);
				} catch (InterruptedException e) {
					Thread.currentThread().interrupt();
					break;
				}
			}
			admitted = !claimed && running;
			if (admitted) {
				claimed = true;
			}
		}
		if (admitted) {
			try {
				serve(client);
			} finally {
				synchronized (lock) {
					claimed = false;
					lock.notifyAll();
				}
			}
		} else {
			rejectBusy(client);
		}
	}

	private void serve(Socket client) {
		ControlConnection connection;
		try {
			client.setTcpNoDelay(true);
			connection = new ControlConnection(client);
		} catch (IOException e) {
			NeuroGenesisMod.LOGGER.warn("Control client setup failed: {}", e.toString());
			closeQuietly(client);
			return;
		}
		synchronized (lock) {
			current = connection;
		}
		NeuroGenesisMod.LOGGER.info("Control client connected: {}", connection.describe());
		lockstep.attach(connection);
		try (DataInputStream in = new DataInputStream(new BufferedInputStream(client.getInputStream(), 1 << 16))) {
			byte[] frame;
			while (running && (frame = FrameCodec.read(in)) != null) {
				lockstep.submit(connection, Request.parseFrom(frame));
			}
		} catch (IOException e) {
			if (running && !connection.isClosed()) {
				NeuroGenesisMod.LOGGER.warn("Control client {} dropped: {}", connection.describe(), e.toString());
			}
		} finally {
			connection.close();
			lockstep.detach(connection); // queued before the next client's attach: the session is released first
			synchronized (lock) {
				current = null;
			}
			NeuroGenesisMod.LOGGER.info("Control client disconnected: {}", connection.describe());
		}
	}

	/** Answers the client's first request with BUSY (so it learns why at once) and disconnects it. */
	private void rejectBusy(Socket client) {
		String holder;
		synchronized (lock) {
			holder = current != null ? current.describe() : "another client";
		}
		NeuroGenesisMod.LOGGER.info("Control client {} rejected: {} is connected", client.getRemoteSocketAddress(), holder);
		try (client) {
			client.setSoTimeout(BUSY_READ_TIMEOUT_MILLIS);
			byte[] frame = FrameCodec.read(new DataInputStream(new BufferedInputStream(client.getInputStream())));
			long id = frame == null ? 0 : Request.parseFrom(frame).getRequestId();
			Response busy = Response.newBuilder().setRequestId(id).setError(Error.newBuilder()
				.setCode(Error.Code.BUSY)
				.setMessage("another client is connected (" + holder + "); the server serves one client at a time"))
				.build();
			FrameCodec.write(new DataOutputStream(client.getOutputStream()), busy.toByteArray());
		} catch (IOException e) {
			// the client went away or sent nothing in time: just disconnect it
		}
	}

	private static void closeQuietly(Socket socket) {
		try {
			socket.close();
		} catch (IOException ignored) {
		}
	}

	public void stop() {
		running = false;
		ControlConnection connection;
		synchronized (lock) {
			connection = current;
			lock.notifyAll();
		}
		if (connection != null) {
			connection.close();
		}
		ServerSocket socket = serverSocket;
		if (socket != null) {
			try {
				socket.close();
			} catch (IOException ignored) {
			}
		}
	}
}
